import argparse
import ujson as json
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModel, AutoTokenizer
from transformers.optimization import get_linear_schedule_with_warmup
from torch.optim import AdamW
from evaluate import *
from model import DocREModel
from prepro_percentage_word import read_docred_fuse

from utils import *


def master_params(optimizer):
    for group in optimizer.param_groups:
        for p in group['params']:
            yield p


def train(args, model, train_features, dev_features, test_features):
    def finetune(features, optimizer, num_epoch, num_steps):
        best_score = -1
        train_dataloader = DataLoader(features, batch_size=args.train_batch_size, shuffle=True, collate_fn=collate_fn,
                                      drop_last=True)
        train_iterator = range(int(num_epoch))
        total_steps = int(len(train_dataloader) * num_epoch // args.gradient_accumulation_steps)
        warmup_steps = int(total_steps * args.warmup_ratio)
        scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps,
                                                    num_training_steps=total_steps)
        print("Total steps: {}".format(total_steps))
        print("Warmup steps: {}".format(warmup_steps))
        for epoch in train_iterator:
            model.zero_grad()
            for step, batch in enumerate(train_dataloader):
                model.train()
                inputs = {'input_ids': batch[0].to(args.device),
                          'attention_mask': batch[1].to(args.device),
                          'labels': batch[2],
                          'entity_pos': batch[3],
                          'hts': batch[4],
                          "counter_mask_input_ids": batch[5].to(args.device),
                          "counter_mask_mask": batch[6].to(args.device),
                          "entity_name_pos": batch[7],
                          }
                outputs = model(**inputs)
                loss = outputs[0] / args.gradient_accumulation_steps
                loss.backward()
                if step % args.gradient_accumulation_steps == 0:
                    if args.max_grad_norm > 0:
                        torch.nn.utils.clip_grad_norm_(master_params(optimizer), args.max_grad_norm)
                    optimizer.step()
                    scheduler.step()
                    model.zero_grad()
                    num_steps += 1

                if (step + 1) == len(train_dataloader) - 1 or (
                        args.evaluation_steps > 0 and num_steps % args.evaluation_steps == 0 and step % args.gradient_accumulation_steps == 0):
                    dev_score, dev_output = evaluate(args, model, dev_features, tag="dev")
                    dev_output.update({"epoch": epoch})
                    print(dev_output)
                    with open(args.result_path + args.name + '.csv', 'a', newline='') as f:
                        writer = csv.writer(f)
                        if args.dev_file.find("env") > 0:
                            result = [epoch, dev_output["F1"], dev_output["F1_ign"], dev_output["P"],
                                      dev_output["R"],
                                      dev_output["F1_intra"],
                                      dev_output["F1_inter"]]
                        else:
                            result = [epoch, dev_output["F1"], dev_output["F1_ign"], dev_output["F1_freq"],
                                      dev_output["F1_long_tail"],
                                      dev_output["F1_intra"],
                                      dev_output["F1_inter"]]
                        writer.writerow(result)
                    if dev_score > best_score:
                        best_score = dev_score
                        pred = report(args, model, test_features)
                        with open("result.json", "w") as fh:
                            json.dump(pred, fh)
                        if args.save_path != "":
                            if args.reserve_entity>0 and args.reserve_entity>0:
                                torch.save(model.state_dict(), args.save_path + args.name + ".pkl")
                            else:
                                torch.save(model.state_dict(), args.save_path + args.loss_fn+"_"+str(args.seed) + ".pkl")
        return num_steps

    new_layer = ["head_extractor", "tail_extractor", "bilinear"]
    optimizer_grouped_parameters = [
        {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in new_layer)], },
        {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in new_layer)], "lr": args.classifier_lr},
    ]

    optimizer = AdamW(optimizer_grouped_parameters, lr=args.learning_rate, eps=args.adam_epsilon)
    num_steps = 0
    set_seed(args)
    model.zero_grad()
    finetune(train_features, optimizer, args.num_train_epochs, num_steps)


def evaluate(args, model, features, tag="dev"):
    dataloader = DataLoader(features, batch_size=args.test_batch_size, shuffle=False, collate_fn=collate_fn,
                            drop_last=False)
    preds = []
    # pred_couns=[]
    # pred_alls=[]
    for batch in dataloader:
        model.eval()
        inputs = {'input_ids': batch[0].to(args.device),
                  'attention_mask': batch[1].to(args.device),
                  'entity_pos': batch[3],
                  'hts': batch[4],
                  "counter_mask_input_ids": batch[5].to(args.device),
                  "counter_mask_mask": batch[6].to(args.device),
                  "entity_name_pos": batch[7],
                  "title":batch[8]
                  }

        with torch.no_grad():
            pred,*_ = model(**inputs)
            pred = pred.cpu().numpy()
            pred[np.isnan(pred)] = 0
            preds.append(pred)
            # pred,pred_all,pred_coun = model(**inputs)
            # pred = pred.cpu().numpy()
            # pred[np.isnan(pred)] = 0
            # preds.append(pred)

            # pred_all = pred_all.cpu().numpy()
            # pred_all[np.isnan(pred_all)] = 0
            # pred_alls.append(pred_all)
            #
            # pred_coun = pred_coun.cpu().numpy()
            # pred_coun[np.isnan(pred_coun)] = 0
            # pred_couns.append(pred_coun)



    preds = np.concatenate(preds, axis=0).astype(np.float32)
    ans = to_official_by_doc(preds, features)
    # pred_alls=np.concatenate(pred_alls, axis=0).astype(np.float32)
    # ans_all = to_official_by_doc(pred_alls, features)
    # pred_couns=np.concatenate(pred_couns, axis=0).astype(np.float32)
    # ans_couns = to_official_by_doc(pred_couns, features)
    with open("./result/json/pred_dev_result.json", "w") as fh:
        json.dump(ans, fh)
    # with open("./result/json/pred_all_dev_result.json", "w") as fh:
    #     json.dump(ans_all, fh)
    # with open("./result/json/pred_couns_dev_result.json", "w") as fh:
    #     json.dump(ans_couns, fh)
    if tag == 'dev':
        re_f1, evi_f1, re_f1_ignore_train_annotated, re_f1_ignore_train, re_p, re_r, re_f1_freq, re_f1_long_tail, \
            re_f1_intra, re_f1_inter, re_p_freq, re_r_freq, re_p_long_tail, re_r_long_tail = official_evaluate_benchmark(
            ans, args.data_dir, args.train_file,
            args.dev_file)
    elif tag == 'train':
        re_f1, evi_f1, re_f1_ignore_train_annotated, re_f1_ignore_train, re_p, re_r, re_f1_freq, re_f1_long_tail, re_f1_intra, re_f1_inter, re_p_freq, re_r_freq, re_p_long_tail, re_r_long_tail = official_evaluate_benchmark(
            ans, args.data_dir, args.train_file,
            args.train_file)
    else:
        re_f1, evi_f1, re_f1_ignore_train_annotated, re_f1_ignore_train, re_p, re_r, re_f1_freq, re_f1_long_tail, re_f1_intra, re_f1_inter, re_p_freq, re_r_freq, re_p_long_tail, re_r_long_tail = official_evaluate_benchmark(
            ans, args.data_dir, args.train_file,
            args.test_file)
    if args.dev_file.find("env") > 0:
        output = {"F1": re_f1 * 100,
                  "F1_ign": re_f1_ignore_train_annotated * 100,
                  "P": re_p * 100,
                  "R": re_r * 100,
                  "F1_intra": re_f1_intra * 100,
                  "F1_inter": re_f1_inter * 100,
                  }
    else:
        output = {
            "F1": re_f1 * 100,
            "F1_ign": re_f1_ignore_train_annotated * 100,
            "F1_freq": re_f1_freq * 100,
            "F1_long_tail": re_f1_long_tail * 100,
            "F1_intra": re_f1_intra * 100,
            "F1_inter": re_f1_inter * 100
        }
    return re_f1, output


def report(args, model, features):
    dataloader = DataLoader(features, batch_size=args.test_batch_size, shuffle=False, collate_fn=collate_fn,
                            drop_last=False)
    preds = []
    for batch in dataloader:
        model.eval()

        inputs = {'input_ids': batch[0].to(args.device),
                  'attention_mask': batch[1].to(args.device),
                  'entity_pos': batch[3],
                  'hts': batch[4],
                  "counter_mask_input_ids": batch[5].to(args.device),
                  "counter_mask_mask": batch[6].to(args.device),

                  "entity_name_pos": batch[7],

                  }

        with torch.no_grad():
            pred, *_ = model(**inputs)
            pred = pred.cpu().numpy()
            pred[np.isnan(pred)] = 0
            preds.append(pred)

    preds = np.concatenate(preds, axis=0).astype(np.float32)
    preds = to_official_by_doc(preds, features)
    return preds


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data_dir", default="./dataset/docred", type=str)
    parser.add_argument("--transformer_type", default="bert", type=str)
    parser.add_argument("--model_name_or_path", default="bert-base-cased", type=str)

    parser.add_argument("--train_file", default="train_annotated.json", type=str)
    parser.add_argument("--dev_file", default="dev.json", type=str)
    parser.add_argument("--test_file", default="test.json", type=str)
    parser.add_argument("--save_path", default="./checkpoint/", type=str)

    parser.add_argument("--load_path", default="", type=str)
    parser.add_argument("--result_path", default="./result/", type=str)
    parser.add_argument("--config_name", default="", type=str,
                        help="Pretrained config name or path if not the same as model_name")
    parser.add_argument("--tokenizer_name", default="", type=str,
                        help="Pretrained tokenizer name or path if not the same as model_name")
    parser.add_argument("--max_seq_length", default=1024, type=int,
                        help="The maximum total input sequence length after tokenization. Sequences longer "
                             "than this will be truncated, sequences shorter will be padded.")
    parser.add_argument("--classifier_lr", default=1e-4, type=float,
                        help="The initial learning rate for Classifier.")
    parser.add_argument("--train_batch_size", default=4, type=int,
                        help="Batch size for training.")
    parser.add_argument("--test_batch_size", default=8, type=int,
                        help="Batch size for testing.")
    parser.add_argument("--gradient_accumulation_steps", default=1, type=int,
                        help="Number of updates steps to accumulate before performing a backward/update pass.")
    parser.add_argument("--num_labels", default=4, type=int,
                        help="Max number of labels in prediction.")
    parser.add_argument("--learning_rate", default=5e-5, type=float,
                        help="The initial learning rate for Adam.")
    parser.add_argument("--adam_epsilon", default=1e-6, type=float,
                        help="Epsilon for Adam optimizer.")
    parser.add_argument("--max_grad_norm", default=1.0, type=float,
                        help="Max gradient norm.")
    parser.add_argument("--warmup_ratio", default=0.06, type=float,
                        help="Warm up ratio for Adam.")
    parser.add_argument("--num_train_epochs", default=30.0, type=float,
                        help="Total number of training epochs to perform.")
    parser.add_argument("--evaluation_steps", default=-1, type=int,
                        help="Number of training steps between evaluations.")

    parser.add_argument("--gamma_neg", default=0.7, type=float,
                        help="Gamma for negative class")
    parser.add_argument("--gamma_pos", default=0.7, type=float,
                        help="Gamma for positive class")
    parser.add_argument("--tau", default=2.0, type=float, help="tau")
    parser.add_argument("--tau_base", default=1.0, type=float, help="tau_base")
    parser.add_argument("--lambda_1", default=1.0, type=float, help="lambda_1")
    parser.add_argument("--lambda_2", default=1.0, type=float, help="lambda_2")
    parser.add_argument("--lambda_3", default=1.0, type=float, help="lambda_3")

    parser.add_argument("--seed", type=int, default=66,
                        help="random seed for initialization")
    parser.add_argument("--num_class", type=int, default=97,
                        help="Number of relation types in dataset.")
    parser.add_argument("--gpu_id", default="1", type=str)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--loss_fn", choices=["AFL", "ATL", "PEMSCL","NCRL"], default="AFL", type=str)
    parser.add_argument("--reserve_entity", default=1, type=int)
    parser.add_argument("--reserve_word", default=1, type=int)
    parser.add_argument("--is_globel_word", action="store_true")
    parser.add_argument("--is_globel_entity", action="store_true")
    args = parser.parse_args()
    name = "HCC+{}+lr+{}".format(args.loss_fn,args.learning_rate)
    print("*" * 40)
    if args.is_globel_word:
        print("globel masked word {}%".format(args.reserve_word * 10))
        name = name + "_gw"
    else:
        print("masked word {}".format(args.reserve_word))
    name = name + "_w{}".format(args.reserve_word)
    if args.is_globel_entity:
        print("globel masked entity {}%".format(args.reserve_entity * 10))
        name = name + "_ge"
    else:
        print("masked entity {}".format(args.reserve_entity))
    name = name + "_e{}".format(args.reserve_entity) + args.transformer_type + "_seed_{}".format(args.seed)
    print(args.seed)
    print(args)
    if args.dev_file.find("env") > 0:
        name = name + "_env_{}".format(args.transformer_type)
    args.name = name
    device = torch.device("cuda:" + args.gpu_id if torch.cuda.is_available() else "cpu")
    args.n_gpu = torch.cuda.device_count()
    args.device = device

    config = AutoConfig.from_pretrained(
        args.config_name if args.config_name else args.model_name_or_path,
        num_labels=args.num_class,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer_name if args.tokenizer_name else args.model_name_or_path,
    )

    read = read_docred_fuse
    train_file = os.path.join(args.data_dir, args.train_file)
    dev_file = os.path.join(args.data_dir, args.dev_file)
    test_file = os.path.join(args.data_dir, args.test_file)
    file_name_str = ""
    if args.is_globel_word:
        file_name_str = file_name_str + "gw"
    file_name_str = file_name_str + str(args.reserve_word)
    if args.is_globel_entity:
        file_name_str = file_name_str + "ge"
    if args.dev_file.find("env") > 0:
        file_name_str = file_name_str + "env"
    file_name_str = file_name_str + str(args.reserve_entity) + args.transformer_type
    train_out_file = os.path.join(args.data_dir, "ref/train" + "_" + file_name_str + ".pkl")
    dev_out_file = os.path.join(args.data_dir, "ref/dev" + "_" + file_name_str + ".pkl")
    test_out_file = os.path.join(args.data_dir, "ref/test" + "_" + file_name_str + ".pkl")

    if not os.path.exists(train_out_file):

        train_features = read(train_file, train_out_file, tokenizer, args, max_seq_length=args.max_seq_length)
        dev_features = read(dev_file, dev_out_file, tokenizer, args, max_seq_length=args.max_seq_length)
        test_features = read(test_file, test_out_file, tokenizer, args, max_seq_length=args.max_seq_length)
    else:

        train_features = load_pkl(train_out_file)
        dev_features = load_pkl(dev_out_file)
        test_features = load_pkl(test_out_file)

    model = AutoModel.from_pretrained(
        args.model_name_or_path,
        from_tf=bool(".ckpt" in args.model_name_or_path),
        config=config,
    )

    config.cls_token_id = tokenizer.cls_token_id
    config.sep_token_id = tokenizer.sep_token_id
    config.transformer_type = args.transformer_type
    config.alpha = args.alpha
    config.beta = args.beta
    config.reserve_entity = args.reserve_entity
    config.reserve_word = args.reserve_word
    set_seed(args)
    model = DocREModel(args, config, model, num_labels=args.num_labels)
    model.to(device)

    if args.load_path == "":  # Training
        train(args, model, train_features, dev_features, test_features)
    else:  # Testing
        model.load_state_dict(torch.load(args.load_path, weights_only=True, map_location=device))
        dev_score, dev_output = evaluate(args, model, dev_features, tag="dev")
        print(dev_output)

        save_csv("dev.csv", dev_output, args)
        test_socre, test_output = evaluate(args, model, test_features, tag="test")
        print(test_output)

        save_csv("test.csv", test_output, args)

        pred = report(args, model, dev_features)
        with open("./result/json/" + args.name + "_dev_result.json", "w") as fh:
            json.dump(pred, fh)


if __name__ == "__main__":
    main()
