import sys
import json
import torch
import torch.nn as nn
from pathlib import Path
from transformers import AutoTokenizer, RobertaModel
from transformers.modeling_outputs import SequenceClassifierOutput
from safetensors.torch import load_file


# CUSTOM MODEL ARCHITECTURE 
# ==========================================
class RobertaForPlausibilityRegression(nn.Module):
    def __init__(self, model_name="roberta-base"):
        super().__init__()
        self.roberta = RobertaModel.from_pretrained(model_name)
        hidden_size = self.roberta.config.hidden_size
        self.regression_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Dropout(0.1), 
            nn.Linear(hidden_size, 1)
        )

    def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
        outputs = self.roberta(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        cls_repr = outputs.last_hidden_state[:, 0, :]
        raw_score = self.regression_head(cls_repr).squeeze(-1)
        
        # Model naturally bounds outputs between 1 and 5
        predictions = 1 + 4 * torch.sigmoid(raw_score)

        return SequenceClassifierOutput(
            loss=None,
            logits=predictions.unsqueeze(-1)
        )
# ==========================================

# def format_roberta_input(sample, tokenizer):
#     """Serializes the JSON fields into a single text string."""
#     precontext = sample.get("precontext", "")
#     sentence = sample.get("sentence", "")
#     ending = sample.get("ending", "")
#     meaning = sample.get("judged_meaning", "")
#     example = sample.get("example_sentence", "")
    
#     sep = tokenizer.sep_token
#     return f"{precontext} {sep} {sentence} {sep} {ending} {sep} {meaning}: {example}"

def format_roberta_input(sample, tokenizer):
    """Convert a data row into a single string for model input.

    Format: <story> [SEP] <sense definition>: <example sentence>
    """
    precontext = sample.get("precontext", "")
    sentence   = sample.get("sentence", "")
    ending     = sample.get("ending", "") if sample.get("ending", "") else ""
    sense_def  = sample.get("judged_meaning", "")
    example    = sample.get("example_sentence", "")

    story_parts = [precontext, sentence]
    if ending:
        story_parts.append(ending)
    story = ' '.join(story_parts)
    sep = tokenizer.sep_token
    sense_info = f"{sense_def}: {example}"
    return f"{story} [SEP] {sense_info}"

def main():
    if len(sys.argv) < 3:
        print("Usage: python predict.py <input_json> <output_jsonl>")
        sys.exit(1)
        
    input_path = sys.argv[1]
    output_path = sys.argv[2]
    
    # Fetch the checkpoints
    ckpt_path = Path(__file__).parent / "checkpoints" / "roberta-finetuned"
    
    print("Loading Tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(ckpt_path, use_fast=False)
    
    print("Building Custom RoBERTa Architecture...")
    model = RobertaForPlausibilityRegression(model_name="roberta-base")
    
    # Load the specific weights into the custom class
    weights_path = ckpt_path / "model.safetensors"
    print(f"Loading weights from {weights_path}...")
    
    state_dict = load_file(weights_path)
    
    model.load_state_dict(state_dict, strict=False) 
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    
    # Load Input Data
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    print("Running Inference...")
    with open(output_path, "w", encoding="utf-8") as f_out:
        for sample_id, sample in data.items():
            text = format_roberta_input(sample, tokenizer)
            inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(device)
            
            with torch.no_grad():
                outputs = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
                
            # Extract the scaled score (already between 1 and 5)
            raw_score = outputs.logits.squeeze().item()
            
            # Round to nearest integer
            prediction = int(round(raw_score))
            
            f_out.write(json.dumps({"id": str(sample_id), "prediction": prediction}) + "\n")

    print(f"Predictions successfully saved to {output_path}")

if __name__ == "__main__":
    main()