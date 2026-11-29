import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizer, PreTrainedModel

def get_model_and_tokenizer(model_id_or_dir: str, device: str):
    model = AutoModelForCausalLM.from_pretrained(
        model_id_or_dir,
        device_map=device,
        torch_dtype=torch.bfloat16,
        attn_implementation="eager" if device=='cpu' else "flash_attention_2",
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id_or_dir)
    return model, tokenizer


def tokenize_prompt_and_output(
    prompt_strs: list[str], 
    output_strs: list[str], 
    tokenizer: PreTrainedTokenizer,
) -> dict[str, torch.Tensor]:
    assert len(prompt_strs) == len(output_strs)

    # 不能拼接后再encode，不然可能出现一个token横跨prompt和output的情况，这违背了数据的原意
    encoded_prompts = tokenizer(prompt_strs)
    encoded_outputs = tokenizer(output_strs)
    batch_size = len(prompt_strs)
    max_len = max(len(encoded_prompt) + len(encoded_output) for encoded_prompt, encoded_output in zip(encoded_prompts["input_ids"], encoded_outputs["input_ids"]))
    response_mask = torch.zeros([batch_size, max_len - 1], dtype=torch.int)

    prompt_output_ids = []
    for i, (encoded_prompt, encoded_output) in enumerate(zip(encoded_prompts["input_ids"], encoded_outputs["input_ids"])):
        prompt_ids: list[int] = encoded_prompt
        output_ids: list[int] = encoded_output
        prompt_output_ids.append(prompt_ids + output_ids)
        response_mask[i][len(prompt_ids) - 1: len(prompt_ids) + len(output_ids) - 1] = 1

    prompt_output_ids = tokenizer.pad({"input_ids": prompt_output_ids}, padding_side="right", padding=True, return_tensors="pt")
    return {
        "input_ids": prompt_output_ids["input_ids"][:, :-1],
        "labels": prompt_output_ids["input_ids"][:, 1:],
        "response_mask": response_mask
    }

    

def get_response_log_probs(
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    return_token_entropy: bool = False,
) -> dict[str, torch.Tensor]:
    logits = model(input_ids).logits
    log_probs = torch.log_softmax(logits, dim=-1)
    target_log_probs = torch.gather(log_probs, -1, labels.unsqueeze(-1)).squeeze(-1)
    ret = {
        "log_probs": target_log_probs
    }

    if return_token_entropy:
        probs = torch.softmax(logits, dim=-1)
        ret["token_entropy"] = -torch.sum(probs * log_probs, dim=-1)

    return ret
    



