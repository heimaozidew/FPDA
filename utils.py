import torch
import random
import numpy as np

import pickle
import os


# def set_seed(args):
#     seed = args.seed
#     random.seed(seed)
#     np.random.seed(seed)
#     torch.manual_seed(seed)
#     torch.cuda.manual_seed(seed)
#     if args.n_gpu > 0 and torch.cuda.is_available():
#         torch.cuda.manual_seed_all(seed)
#     torch.backends.cudnn.benchmark = False
#     torch.backends.cudnn.deterministic = True
#
#     os.environ['PYTHONHASHSEED'] = str(seed)

def set_seed(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.n_gpu > 0 and torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)


def collate_fn(batch):
    input_max_len = max([len(f["input_ids"]) for f in batch])
    input_ids = [f["input_ids"] + [0] * (input_max_len - len(f["input_ids"])) for f in batch]
    input_mask = [[1.0] * len(f["input_ids"]) + [0.0] * (input_max_len - len(f["input_ids"])) for f in batch]
    entity_name_pos = [f['e_mask_pos'] for f in batch]

    counter_mask_input_ids = [f['counter_mask_sents'] + [0] * (input_max_len - len(f['counter_mask_sents'])) for f in
                              batch]
    counter_mask_mask = [[1.0] * len(f["counter_mask_sents"]) + [0.0] * (input_max_len - len(f["counter_mask_sents"]))
                         for f
                         in batch]
    labels = [f["labels"] for f in batch]
    entity_pos = [f["entity_pos"] for f in batch]
    hts = [f["hts"] for f in batch]
    input_ids = torch.tensor(input_ids, dtype=torch.long)
    input_mask = torch.tensor(input_mask, dtype=torch.float)
    counter_mask_input_ids = torch.tensor(counter_mask_input_ids, dtype=torch.long)
    counter_mask_mask = torch.tensor(counter_mask_mask, dtype=torch.float)
    title=[f["title"] for f in batch]
    output = (
        input_ids, input_mask, labels, entity_pos, hts, counter_mask_input_ids, counter_mask_mask, entity_name_pos,title)
    return output


def save_pkl(path, data):
    with open(path, 'wb') as output:
        pickle.dump(data, output)


def load_pkl(path):
    with open(path, 'rb') as output:
        result = pickle.load(output)
    return result


import csv


def save_csv(path, output, args):
    with open(args.result_path + path, 'a', newline='') as f:
        writer = csv.writer(f)
        if args.dev_file.find("env") < 0:
            dev_result = [output["F1"], output["F1_ign"], output["F1_freq"],
                          output["F1_long_tail"],
                          output["F1_intra"],
                          output["F1_inter"],
                          args.reserve_word,
                          args.is_globel_word,
                          args.reserve_entity,
                          args.is_globel_entity,
                          args.beta,
                          args.loss_fn, args.seed]
        else:
            dev_result = [output["F1"], output["F1_ign"], output["P"],
                          output["R"],
                          output["F1_intra"],
                          output["F1_inter"],
                          args.reserve_word,
                          args.is_globel_word,
                          args.reserve_entity,
                          args.is_globel_entity,
                          args.beta,
                          args.loss_fn, args.seed]
        writer.writerow(dev_result)
