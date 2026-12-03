import copy
import pytest
import torch

from genetic_algorithm import (
  select, crossover, mutate, genetic_algorithm,
  select_tensor, crossover_tensor, mutate_tensor, genetic_algorithm_tensor
)
from utils.utils import set_seed, proportion_of_nonspace_symbols
from utils.wandb_utils import setup_wandb


@pytest.fixture(scope="module")
def deterministic_result():
  set_seed(496)


def test_selection():
  population = [
    "asfdjlkaelc",
    "asfdjlkael!"
  ]

  new_pop = select(population, proportion_of_nonspace_symbols)
  assert new_pop[0] == population[1]
  assert new_pop[1] == population[0]
  assert id(new_pop[0]) == id(population[1])
  assert id(new_pop[1]) == id(population[0])


def test_crossover(deterministic_result):
  parents = [
    "asdjlkjakle",
    "jioejoijosj"
  ]

  offspring = crossover(parents)
  assert offspring != parents[0] and offspring != parents[1], \
    "Offspring should not be the same as parents"
  assert id(offspring) != id(parents[0]) and id(offspring) != id(parents[1]), \
    "Offspring should be a new list"
  assert len(offspring) == len(parents[0]) and len(offspring) == len(parents[1]), \
    f"Offspring should have the same dim as parents, actual: {len(offspring)}"


def test_mutate(deterministic_result):
  population = [["e"] * 10, ["d"] * 10]
  for p in population:
    mp = copy.deepcopy(p)
    mutate(mp, genes=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15])
    assert mp != p, "Expect inplace mutation of an individual"


def test_genetic_algorithm_basic(deterministic_result):
  n = 60
  d = 10
  num_of_gen = 90
  genes = [0, 1, 2, 3]
  fitness = sum

  population = genetic_algorithm(n, d, num_of_gen, genes, fitness)
  assert len(population) == n


def test_selection_tensor():
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  scored_population = torch.randint(0, 10, (8, 32), device=device)

  selected_pop = select_tensor(scored_population)
  for i in range(len(scored_population) - 1):
    assert selected_pop[i, -1] >= selected_pop[i + 1, -1]


  # also test selecting by the first column
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  scored_population = torch.randint(0, 10, (8, 32), device=device)

  selected_pop = select_tensor(scored_population, col=0)
  for i in range(len(scored_population) - 1):
    assert selected_pop[i, 0] >= selected_pop[i + 1, 0]


def test_crossover_tensor():
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  n = 6
  d = 3
  D = d*5
  parents_pool = torch.tensor([
    [1, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [10, 9, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [7, 6, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  ], device=device)
  scored_population = torch.zeros((n, D), device=device)
  crossover_tensor(parents_pool, scored_population)
  assert torch.all(scored_population[:, d:]) == 0
  for i in range(3, 6):
    for j in range(3):
      assert scored_population[i, j] == parents_pool[0, j] or scored_population[i, j] == parents_pool[1, j] or scored_population[i, j] == parents_pool[2, j]


def test_mutate_tensor(deterministic_result):
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  n = 12
  d = 8
  D = d*5
  scored_population = torch.randint(0, 10,(n, D), device=device)
  original = scored_population.clone()

  genes = torch.tensor([-1, -2, -3, -4, -5, -6, -7, -8, -9], device=device)  # mutate only with negative numbers for identifying mutations
  mutate_tensor(scored_population, genes=genes, max_times=10)
  mutate_mask = (scored_population < 0).any(dim=1).to(device)
  mutated_individuals = scored_population[mutate_mask]
  target_mutations = torch.sum((mutated_individuals < 0)[0]).item()  # the num of mutations of the first mutated individual

  assert torch.all((mutated_individuals<0).count_nonzero(dim=1) == target_mutations)  # each mutated individual should have the exact same number of mutations
  assert torch.all(scored_population[:, d:] == original[:, d:])  # the outputs and scores are not mutated


def test_mutate_tensor_partial_scored_population(deterministic_result):
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  n = 12
  d = 5
  D = d*5
  max_times = 3
  scored_population = torch.randint(0, 10,(n, D), device=device)
  original = scored_population.clone()

  genes = torch.tensor([-1, -2, -3, -4, -5, -6, -7, -8, -9], device=device)  # mutate only with negative numbers for identifying mutations
  mutate_tensor(scored_population[3: , :], genes=genes, max_times=max_times)

  # assert that the first 3 rows are not mutated
  assert torch.all(scored_population[:3, :] == original[:3, :])
  # assert that the outputs and scores are not mutated
  assert torch.all(scored_population[3:, d:] == original[3:, d:])

  # Identify mutations
  prompts = scored_population[3:, :d]
  mutation_mask = prompts != original[3:, :d]
  mutation_counts = mutation_mask.sum(dim=1)

  # Assert that no individual exceeds max_times mutations
  assert torch.all(mutation_counts <= max_times)

  # Assert that all selected individuals have the same mutation count
  selected_counts = mutation_counts[mutation_counts > 0]
  if selected_counts.numel() > 0:
      assert torch.all(selected_counts == selected_counts[0])

  # Assert that all replacement genes belong to the gene pool
  assert torch.all(torch.isin(prompts[mutation_mask], genes))


def test_genetic_algorithm_tensor_basic(deterministic_result):
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  n = 9
  d = 12
  D = d*5
  num_of_gen = 30
  k = 10
  genes = torch.arange(10, 21, device=device)  # genes are 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20
  setup_wandb({}, False, "None")

  # basically, maximizing the sum of the first d genes for each individual
  # however, the fitness score is defined by sampling the d genes uniformly 3*d times and summing the results
  def population_fitness_func(population, scored_population=None):
    n, D = population.shape
    d = D // 5
    scored_population = population.clone().to(torch.float32) if scored_population is None else scored_population
    # pytorch uniformly sample from population[i, 0:12] to populate [i, 12: 48]
    indices = torch.randint(0, d, (n, 3*d), device=population.device)
    scored_population[:, d:4*d] = scored_population[:, 0:d].gather(1, indices)
    scored_population[:, 4*d] = torch.sum(scored_population[:, d:4*d], dim=1)

    return scored_population

  scored_population = genetic_algorithm_tensor(n, d, k, num_of_gen, genes, population_fitness_func, device=device)
  assert scored_population.shape == (n, D)
  assert torch.all(scored_population[:, 4*d] == torch.sum(scored_population[:, d:4*d], dim=1))
  assert torch.all(torch.isin(scored_population[:, 0:4*d], genes))


def test_genetic_algorithm_tensor_store_results_on_the_fly(deterministic_result):
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  n = 9
  d = 12
  D = d*5
  num_of_gen = 30
  k = 10
  genes = torch.arange(10, 21, device=device)
  setup_wandb({}, False, "None")

  def population_fitness_func(population, scored_population=None):
    n, D = population.shape
    d = D // 5
    scored_population = population.clone().to(torch.float32) if scored_population is None else scored_population
    indices = torch.randint(0, d, (n, 3*d), device=population.device)
    scored_population[:, d:4*d] = scored_population[:, 0:d].gather(1, indices)
    scored_population[:, 4*d] = torch.sum(scored_population[:, d:4*d], dim=1)

    return scored_population

  store_results_calls = []
  def store_results_wrapper(scored_population, epoch):
    nonlocal store_results_calls
    store_results_calls.append(scored_population.clone())

  _ = genetic_algorithm_tensor(n, d, k, num_of_gen, genes, population_fitness_func, device=device, interval=10, store_results=store_results_wrapper)
  assert len(store_results_calls) == 4 # ensure that store_results was called the exact number of times 3 (calls during evolution) + 1 (the initial call)