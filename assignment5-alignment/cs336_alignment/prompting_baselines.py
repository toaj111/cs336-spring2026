from vllm_utils import VLLMServer
import json
import argparse
from cs336_alignment.drgrpo_grader import r1_zero_reward_fn, question_only_reward_fn
import os
from pathlib import Path

def get_answer(raw_answer: str) -> str:
    return raw_answer.rsplit("####", 1)[-1].strip()

def get_rewards(response: str, answer: str, prompt_strategy: str) -> dict[str, float]:
    if prompt_strategy == "question_only":
        return question_only_reward_fn(response, answer)
    else:
        return r1_zero_reward_fn(response, answer)

if __name__ == "__main__":
    results_dir = Path("cs336_alignment/experiment_results")
    os.makedirs(results_dir, exist_ok=True)
    vllm_server = VLLMServer("/home/taj/olmo-2-1b")
    vllm_server.start()
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default="question_only", choices=["question_only", "r1_zero", "r1_zero_three_shot"])
    args = parser.parse_args()
    prompt_strategy = args.prompt
    if prompt_strategy == "question_only":
        file_name = "cs336_alignment/prompts/question_only.prompt"
    elif prompt_strategy == "r1_zero":
        file_name = "cs336_alignment/prompts/r1_zero.prompt"
    elif prompt_strategy == "r1_zero_three_shot":
        file_name = "cs336_alignment/prompts/r1_zero_three_shot_gsm8k.prompt"
    
    with open(file_name, "r", encoding="utf-8") as f:
        template = f.read()

    prompts = []
    answers = []
    with open("data/gsm8k/test.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            task = json.loads(line)
            question = task["question"]
            raw_answer = task["answer"]
            answer = get_answer(raw_answer)
            prompt = template.replace("{question}", question)
            prompts.append(prompt)
            answers.append(answer)


    sampling_params = {
        "temperature": 1.0,
        "max_tokens": 512,
        "seed": 42,
        "n": 1,
    }
    
    if prompt_strategy != "question_only":
        sampling_params['stop'] = ["</answer>"]
        sampling_params['include_stop_str_in_output'] = True

    responses = vllm_server.generate_completions(prompts[:200], sampling_params, 4)
    vllm_server.stop()
    # assert len(responses) == len(answers), "responses should has the same length as answers"

    category1_cnt = 0
    category2_cnt = 0
    category3_cnt = 0

    n = len(responses)
    results = []
    
    for i in range(n):
        response = responses[i].text
        answer = answers[i]
        rewards = get_rewards(response, answer, prompt_strategy) 

        results.append(
            {
                "prompt": prompts[i],
                "response": response,
                "answer": answer,
                "reward": rewards["reward"],
                "format_reward": rewards["format_reward"],
                "answer_reward": rewards["answer_reward"],
            }
        )
        if rewards["reward"] == 1.0:
            category1_cnt += 1
        elif rewards["format_reward"] == 1.0:
            category2_cnt += 1
        else:
            category3_cnt += 1

    with open(results_dir / f"{prompt_strategy}_result.json", "w", encoding="utf-8") as f:
        json.dump(results, f)
    
    summary = {
        "tasks_num": n,
        "accuracy": category1_cnt / n,
        "category2_percentage": category2_cnt / n,
        "category3_precentage": category3_cnt / n, 
    }

    with open(results_dir / f"{prompt_strategy}_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f)