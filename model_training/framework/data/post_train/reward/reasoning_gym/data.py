from datasets import load_dataset, Dataset
import reasoning_gym

def return_dataset(dataset_id):
    dataset = load_dataset(dataset_id, split="train", streaming=True)
    dataset = dataset.shuffle(seed=42, buffer_size=5000)
    return dataset





# ------––––––––––––––––––––––––––––––------––––––––––––––––––––––––––––––
# Reasoning_gym



# from data import return_dataset

# DATASET_ID = "project-numina/NuminaMath-CoT"
# dataset = return_dataset(DATASET_ID)
# sample = next(iter(dataset))
# print(sample.keys())
# print(f"{sample["problem"]}")
# print(f"{sample["solution"]}")




def create_dataset(n_numbers, size, seed):
    return reasoning_gym.create_dataset(
        "countdown",
        size=size,
        seed=seed,
        min_numbers=n_numbers,
        max_numbers=n_numbers,
        min_value=1,
        max_value=30,
        min_target=10,
        max_target=100
    )



