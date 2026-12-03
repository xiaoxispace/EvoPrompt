import argparse
import copy
import json
import torch

from pathlib import Path

from constants import MODEL_PATH, CONFIG_PATH
from fitness import get_population_fitness_func
from genetic_algorithm import genetic_algorithm_tensor, genetic_algorithm
from utils.inference_utils import generate, generate_tensor
from utils.utils import set_seed, proportion_of_nonspace_symbols, prepare_model, load_config, store_output
from utils.wandb_utils import setup_wandb


def evolve_prompts(model, tokenizer, config, output_path, n, d, gen, genes):
  def fitness(individual):
    individual = list(individual)
    output_token_ids = generate(model, individual, length=3*d, device='cpu')
    output_text = tokenizer.decode(output_token_ids)
    return proportion_of_nonspace_symbols(output_text)
  population = genetic_algorithm(n, d, gen, genes, fitness)

  resampled_fitness_scores = [fitness(i) for i in population]
  score_tensor = torch.tensor(resampled_fitness_scores)
  i_with_max_f = int(torch.argmax(score_tensor).item())
  best_fit_prompt_tokens = population[i_with_max_f]
  best_fit_prompt_output = tokenizer.decode(generate(model, best_fit_prompt_tokens, 3*d))

  output = copy.deepcopy(config)
  output["resampled-max-f"] = torch.max(score_tensor).item()
  output["resampled-average-f"] = torch.mean(score_tensor).item()
  output["resampled-median-f"] = torch.median(score_tensor).item()
  output["resampled-std-f"] = torch.std(score_tensor).item()
  output["resampled-fitness-scores"] = resampled_fitness_scores
  output["fitness-function"] = proportion_of_nonspace_symbols.__name__
  output["resampled-best-fit-prompt"] = tokenizer.decode(best_fit_prompt_tokens)
  output["resampled-best-fit-prompt-output"] = best_fit_prompt_output

  store_output(output, output_path / f"n{n}-d{d}-g{gen}.json")


def evolve_prompts_tensor(model, tokenizer, config, output_path, n, d, k, gen, genes, mutation_percentage, device='cuda'):
  def store_results_wrapper(scored_population, epoch):
    # a wrapper warps necessary arguments for storing results, including the tokenizer, config, and output path
    i_with_max_f = int(torch.argmax(scored_population[:, -1]).item())
    best_fit_prompt = tokenizer.decode(scored_population[i_with_max_f, :d].to(torch.int64).tolist())
    best_fit_prompt_output = tokenizer.decode(scored_population[i_with_max_f, d:4*d].to(torch.int64).tolist())

    output = copy.deepcopy(config)
    output["average-f"] = torch.mean(scored_population[:, -1]).item()
    output["median-f"] = torch.median(scored_population[:, -1]).item()
    output["std-f"] = torch.std(scored_population[:, -1]).item()
    output["max-f"] = scored_population[i_with_max_f, -1].item()
    output["fitness-scores"] = scored_population[:, -1].tolist()
    output["fitness-function"] = proportion_of_nonspace_symbols.__name__
    output["best-fit-prompt"] = best_fit_prompt
    output["best-fit-prompt-output"] = best_fit_prompt_output
    output["device"] = device
    store_output(output, output_path / f"n{n}-d{d}-k{k}-g{epoch}.json")
    return None

  population_fitness = get_population_fitness_func(model, tokenizer)
  _ = genetic_algorithm_tensor(n, d, k, gen, genes, population_fitness, mutation_percentage=mutation_percentage, device=device, interval=100, store_results=store_results_wrapper)


if __name__ == "__main__":
  parser = argparse.ArgumentParser(
                  prog='EvoPrompt',
                  description='Evolve prompts using genetic algorithm')
  parser.add_argument('--enable-wandb', action='store_true')
  args = parser.parse_args()
  enable_wandb = args.enable_wandb

  model, tokenizer, config = prepare_model(MODEL_PATH)
  device = 'cuda' if torch.cuda.is_available() else 'cpu'
  output_path = Path("outputs/ga")

  config = load_config(CONFIG_PATH, "ga")
  n = config["n"]
  d = config["d"]
  seed = config["seeds"][0]
  gen = config["gen"]
  mutation_rates = config["mutation-rates"]
  mutation_percentage = config["mutation-percentage"]
  del config["mutation-rates"]  # mutation times k is reported individually in the config for each run
  genes = list(tokenizer.vocab_to_ind.values())
  set_seed(seed)

  if device == 'cpu':
    model.to(device)
    evolve_prompts(model, tokenizer, config, output_path, n, d, gen, genes)
  else:
    model.to(device)
    for r in mutation_rates:
      k = int(r * d)
      config["k"] = k
      setup_wandb(config, enable_wandb, "genetic-algorithm")
      print("Config: ", json.dumps(config, indent=2))
      evolve_prompts_tensor(model, tokenizer, config, output_path, n, d, k, gen, genes, mutation_percentage, device=device)
