from tqdm import tqdm
import ujson as json
from utils import *
import copy

docred_rel2id = json.load(open('meta/rel2id.json', 'r'))
cdr_rel2id = {'1:NR:2': 0, '1:CID:2': 1}
gda_rel2id = {'1:NR:2': 0, '1:GDA:2': 1}


def chunks(l, n):
    res = []
    for i in range(0, len(l), n):
        assert len(l[i:i + n]) == n
        res += [l[i:i + n]]
    return res


def read_docred(file_in, file_out, tokenizer, args, max_seq_length=1024):
    i_line = 0
    pos_samples = 0
    neg_samples = 0
    features = []
    if file_in == "":
        return None
    with open(file_in, "r") as fh:
        data = json.load(fh)
    word_freq = [i[0] for i in load_pkl(args.data_dir + "/ref/word_freq.pkl")[:args.reserve_word]]

    for sample in tqdm(data, desc="Example"):
        sents = []
        sent_map = []
        freq_mask_sents = []
        freq_mask_map = []

        entities = sample['vertexSet']
        entity_start, entity_end = [], []
        for entity in entities:
            for mention in entity:
                sent_id = mention["sent_id"]
                pos = mention["pos"]
                entity_start.append((sent_id, pos[0],))
                entity_end.append((sent_id, pos[1] - 1,))

        for i_s, sent in enumerate(sample['sents']):
            new_map = {}
            for i_t, token in enumerate(sent):
                tokens_wordpiece = tokenizer.tokenize(token)
                if (i_s, i_t) in entity_start:
                    tokens_wordpiece = ["*"] + tokens_wordpiece
                if (i_s, i_t) in entity_end:
                    tokens_wordpiece = tokens_wordpiece + ["*"]

                new_map[i_t] = len(sents)
                sents.extend(tokens_wordpiece)
            new_map[i_t + 1] = len(sents)
            sent_map.append(new_map)

        for i_s, sent in enumerate(sample['sents']):
            for i_t, token in enumerate(sent):
                tokens_wordpiece = tokenizer.tokenize(token)
                if token not in word_freq:
                    tokens_wordpiece = [tokenizer.mask_token for i in tokenizer.tokenize(token)]
                if (i_s, i_t) in entity_start:
                    tokens_wordpiece = ["*"] + tokens_wordpiece
                if (i_s, i_t) in entity_end:
                    tokens_wordpiece = tokens_wordpiece + ["*"]

                freq_mask_sents.extend(tokens_wordpiece)

        train_triple = {}
        if "labels" in sample:
            for label in sample['labels']:
                if 'evidence' in label:
                    evidence = label['evidence']
                    r = int(docred_rel2id[label['r']])
                    if (label['h'], label['t']) not in train_triple:
                        train_triple[(label['h'], label['t'])] = [
                            {'relation': r, 'evidence': evidence}]
                    else:
                        train_triple[(label['h'], label['t'])].append(
                            {'relation': r, 'evidence': evidence})
                else:
                    r = int(docred_rel2id[label['r']])
                    if (label['h'], label['t']) not in train_triple:
                        train_triple[(label['h'], label['t'])] = [
                            {'relation': r}]
                    else:
                        train_triple[(label['h'], label['t'])].append(
                            {'relation': r})
        entity_mask_sent = copy.deepcopy(sents)
        entity_pos = []

        e_mask_pos = []
        for e in entities:
            entity_pos.append([])
            e_mask_pos.append([])
            for m in e:
                start = sent_map[m["sent_id"]][m["pos"][0]]
                end = sent_map[m["sent_id"]][m["pos"][1]]
                entity_pos[-1].append((start, end,))
                entity_mask_sent[start:end] = [tokenizer.mask_token] * (end - start)

        relations, hts = [], []
        for h, t in train_triple.keys():
            relation = [0] * len(docred_rel2id)
            for mention in train_triple[h, t]:
                relation[mention["relation"]] = 1
            relations.append(relation)
            hts.append([h, t])
            pos_samples += 1

        for h in range(len(entities)):
            for t in range(len(entities)):
                if h != t and [h, t] not in hts:
                    relation = [1] + [0] * (len(docred_rel2id) - 1)
                    relations.append(relation)
                    hts.append([h, t])
                    neg_samples += 1

        assert len(relations) == len(entities) * (len(entities) - 1)

        sents = sents[:max_seq_length - 2]
        input_ids = tokenizer.convert_tokens_to_ids(sents)
        input_ids = tokenizer.build_inputs_with_special_tokens(input_ids)

        entity_name = tokenizer.convert_tokens_to_ids(entity_name)
        entity_name = tokenizer.build_inputs_with_special_tokens(entity_name)

        entity_mask_sent = tokenizer.convert_tokens_to_ids(entity_mask_sent)
        entity_mask_sent = tokenizer.build_inputs_with_special_tokens(entity_mask_sent)

        freq_mask_sents = tokenizer.convert_tokens_to_ids(freq_mask_sents)
        freq_mask_sents = tokenizer.build_inputs_with_special_tokens(freq_mask_sents)

        assert len(freq_mask_sents) == len(input_ids) == len(entity_mask_sent)
        i_line += 1
        feature = {'input_ids': input_ids,
                   'entity_pos': entity_pos,
                   'labels': relations,
                   'hts': hts,
                   'title': sample['title'],
                   "e_mask_pos": e_mask_pos,
                   "entity_mask_sent": entity_mask_sent,
                   "entity_name": entity_name,
                   "freq_mask_sents": freq_mask_sents
                   }
        features.append(feature)
    save_pkl(file_out, features)
    print("# of documents {}.".format(i_line))
    print("# of positive examples {}.".format(pos_samples))
    print("# of negative examples {}.".format(neg_samples))
    return features


def sorted_role(x):
    return x[-1]


def read_docred_fuse(file_in, file_out, tokenizer, args, max_seq_length=1024):
    i_line = 0
    pos_samples = 0
    neg_samples = 0
    features = []
    if file_in == "":
        return None
    freq_word_dict = {}
    freq_path = file_out.split("/")
    del freq_path[-1]
    if args.is_globel_word and file_in.find("train") >= 0:
        freq_path = "/".join(freq_path) + "/freq_train_word.pkl"
    elif args.is_globel_word and file_in.find("dev") >= 0:
        freq_path = "/".join(freq_path) + "/freq_dev_word.pkl"
    else:
        freq_path = "/".join(freq_path) + "/freq_test_word.pkl"
    if not os.path.exists(freq_path):
        with open(file_in, "r") as fh:
            datas = json.load(fh)
            for data in datas:
                for sent in data["sents"]:
                    for word in sent:
                        if word not in freq_word_dict:
                            freq_word_dict[word] = 0
                        freq_word_dict[word] += 1
        freq_word_dict = [(key, freq_word_dict[key]) for key in freq_word_dict]
        freq_word_dict = sorted(freq_word_dict, key=sorted_role, reverse=True)
        save_pkl(freq_path, freq_word_dict)
    else:
        freq_word_dict = load_pkl(freq_path)

    total_num = 0
    for fre in freq_word_dict:
        total_num += sorted_role(fre)
    freq_statistics = []
    current_num = 0
    for fre in freq_word_dict:
        current_num += sorted_role(fre)
        freq_statistics.append((fre[0], (current_num / total_num) * 100))
    freq_word_dict = [key for key in freq_statistics if key[-1] > args.reserve_word * 10]

    freq_entity_dict = {}
    freq_path = file_out.split("/")
    del freq_path[-1]
    if args.is_globel_word and file_in.find("train") >= 0:
        freq_path = "/".join(freq_path) + "/freq_train_entity.pkl"
    elif args.is_globel_word and file_in.find("dev") >= 0:
        freq_path = "/".join(freq_path) + "/freq_dev_entity.pkl"
    else:
        freq_path = "/".join(freq_path) + "/freq_test_entity.pkl"

    if not os.path.exists(freq_path):
        with open(file_in, "r") as fh:
            datas = json.load(fh)
            for data in datas:
                for entity in data['vertexSet']:
                    for mention in entity:
                        if mention["name"] not in freq_entity_dict:
                            freq_entity_dict[mention["name"]] = 0
                        freq_entity_dict[mention["name"]] += 1
            freq_entity_dict = [(key, freq_entity_dict[key]) for key in freq_entity_dict.keys()]
            freq_entity_dict = sorted(freq_entity_dict, key=sorted_role, reverse=True)
        save_pkl(freq_path, freq_entity_dict)
    else:
        freq_entity_dict = load_pkl(freq_path)
    total_entity_num = 0
    for fre in freq_entity_dict:
        total_entity_num += sorted_role(fre)
    freq_entity_statistics = []
    current_num = 0
    for fre in freq_entity_dict:
        current_num += sorted_role(fre)
        freq_entity_statistics.append((fre[0], (current_num / total_entity_num) * 100))
    freq_entity_dict = [x for x in freq_entity_statistics if x[-1] > args.reserve_entity * 10]
    with open(file_in, "r") as fh:
        data = json.load(fh)
    for sample in tqdm(data, desc="Example"):
        is_changed = False
        sents = []
        sent_map = []
        counter_mask_sents = []

        entities = sample['vertexSet']
        entity_start, entity_end = [], []
        e_pos = {}
        if args.is_globel_word:
            word_freq_list = [x[0] for x in freq_word_dict]
        else:
            if args.reserve_word >= 0:
                word_freq_dict = {}
                for s in sample["sents"]:
                    for w in s:
                        if w not in word_freq_dict:
                            word_freq_dict[w] = 0
                        word_freq_dict[w] += 1
                word_freq_list = [key for key in word_freq_dict if word_freq_dict[key] < args.reserve_word]
        for entity in entities:
            for mention in entity:
                sent_id = mention["sent_id"]
                pos = mention["pos"]
                entity_start.append((sent_id, pos[0],))
                entity_end.append((sent_id, pos[1] - 1,))
                if sent_id not in e_pos:
                    e_pos[sent_id] = []
                e_pos[sent_id].append((pos[0], pos[1] - 1,))

        for i_s, sent in enumerate(sample['sents']):
            new_map = {}
            for i_t, token in enumerate(sent):
                tokens_wordpiece = tokenizer.tokenize(token)
                if (i_s, i_t) in entity_start:
                    tokens_wordpiece = ["*"] + tokens_wordpiece
                if (i_s, i_t) in entity_end:
                    tokens_wordpiece = tokens_wordpiece + ["*"]

                new_map[i_t] = len(sents)
                if args.reserve_word >= 0:
                    if token in word_freq_list:
                        for tokens_word in tokens_wordpiece:
                            if tokens_word != "*":
                                counter_mask_sents.append(tokenizer.mask_token)
                            else:
                                counter_mask_sents.append(tokens_word)
                        if args.is_globel_word:
                            is_changed = True
                    else:
                        counter_mask_sents.extend(tokens_wordpiece)
                else:
                    counter_mask_sents.extend(tokens_wordpiece)
                sents.extend(tokens_wordpiece)

            new_map[i_t + 1] = len(sents)
            sent_map.append(new_map)

        train_triple = {}
        if "labels" in sample:
            for label in sample['labels']:
                if 'evidence' in label:
                    evidence = label['evidence']
                    r = int(docred_rel2id[label['r']])
                    if (label['h'], label['t']) not in train_triple:
                        train_triple[(label['h'], label['t'])] = [
                            {'relation': r, 'evidence': evidence}]
                    else:
                        train_triple[(label['h'], label['t'])].append(
                            {'relation': r, 'evidence': evidence})
                else:
                    r = int(docred_rel2id[label['r']])
                    if (label['h'], label['t']) not in train_triple:
                        train_triple[(label['h'], label['t'])] = [
                            {'relation': r}]
                    else:
                        train_triple[(label['h'], label['t'])].append(
                            {'relation': r})

        entity_pos = []

        e_mask_pos = []
        for e in entities:
            entity_pos.append([])
            e_mask_pos.append([])
            for m in e:
                start = sent_map[m["sent_id"]][m["pos"][0]]
                end = sent_map[m["sent_id"]][m["pos"][1]]
                entity_pos[-1].append((start, end,))
                if args.is_globel_entity:
                    freq_entity_list = [x[0] for x in freq_entity_dict]
                    if m['name'] not in freq_entity_list:
                        counter_mask_sents[start:end] = sents[start:end]
                        is_changed = True
                else:
                    if args.reserve_entity >= 0:
                        if len(e) > args.reserve_entity:
                            counter_mask_sents[start:end] = sents[start:end]

        relations, hts = [], []
        for h, t in train_triple.keys():
            relation = [0] * len(docred_rel2id)
            for mention in train_triple[h, t]:
                relation[mention["relation"]] = 1
            relations.append(relation)
            hts.append([h, t])
            pos_samples += 1

        for h in range(len(entities)):
            for t in range(len(entities)):
                if h != t and [h, t] not in hts:
                    relation = [1] + [0] * (len(docred_rel2id) - 1)
                    relations.append(relation)
                    hts.append([h, t])
                    neg_samples += 1

        assert len(relations) == len(entities) * (len(entities) - 1)

        sents = sents[:max_seq_length - 2]
        input_ids = tokenizer.convert_tokens_to_ids(sents)
        input_ids = tokenizer.build_inputs_with_special_tokens(input_ids)

        # entity_mask_sent = tokenizer.convert_tokens_to_ids(entity_mask_sent)
        # entity_mask_sent = tokenizer.build_inputs_with_special_tokens(entity_mask_sent)
        counter_mask_sents = tokenizer.convert_tokens_to_ids(counter_mask_sents)
        counter_mask_sents = tokenizer.build_inputs_with_special_tokens(counter_mask_sents)
        assert len(input_ids) == len(counter_mask_sents)
        i_line += 1

        feature = {'input_ids': input_ids,
                   'entity_pos': entity_pos,
                   'labels': relations,
                   'hts': hts,
                   'title': sample['title'],
                   "e_mask_pos": e_mask_pos,
                   "counter_mask_sents": counter_mask_sents,
                   }

        if args.is_globel_entity and args.is_globel_word:
            feature["is_changed"] = is_changed
        features.append(feature)
    save_pkl(file_out, features)
    print("# of documents {}.".format(i_line))
    print("# of positive examples {}.".format(pos_samples))
    print("# of negative examples {}.".format(neg_samples))
    return features


def read_hacred(file_in, file_out, tokenizer, args, max_seq_length=1024):
    docred_rel2id = json.load(open('dataset/HacRED/rel2id.json', 'r'))
    i_line = 0
    pos_samples = 0
    neg_samples = 0
    features = []
    if file_in == "":
        return None
    data = []
    with open(file_in, "r") as fh:
        for line in fh.readlines():
            dict = json.loads(line)
            data.append(dict)

    for sample in tqdm(data, desc="Example"):
        sents = []
        sent_map = []

        entities = sample['vertex_word']
        entity_start, entity_end = [], []
        for entity in entities:
            for mention in entity:
                sent_id = mention["sent_id"]
                pos = mention["pos"]
                entity_start.append((sent_id, pos[0],))
                entity_end.append((sent_id, pos[1] - 1,))
        for i_s, sent in enumerate(sample['sents_word']):
            new_map = {}
            for i_t, token in enumerate(sent):
                tokens_wordpiece = tokenizer.tokenize(token)
                if (i_s, i_t) in entity_start:
                    tokens_wordpiece = ["*"] + tokens_wordpiece
                if (i_s, i_t) in entity_end:
                    tokens_wordpiece = tokens_wordpiece + ["*"]
                new_map[i_t] = len(sents)
                sents.extend(tokens_wordpiece)
            new_map[i_t + 1] = len(sents)
            sent_map.append(new_map)

        train_triple = {}
        if "labels_word" in sample:
            for label in sample['labels_word']:

                r = int(docred_rel2id[label['r']])
                if (label['h'], label['t']) not in train_triple:
                    train_triple[(label['h'], label['t'])] = [
                        {'relation': r}]
                else:
                    train_triple[(label['h'], label['t'])].append(
                        {'relation': r})

        entity_pos = []
        for e in entities:
            entity_pos.append([])
            for m in e:
                start = sent_map[m["sent_id"]][m["pos"][0]]
                end = sent_map[m["sent_id"]][m["pos"][1]]
                entity_pos[-1].append((start, end,))

        relations, hts = [], []
        for h, t in train_triple.keys():
            if h != t:
                relation = [0] * len(docred_rel2id)
                for mention in train_triple[h, t]:
                    relation[mention["relation"]] = 1

                relations.append(relation)
                hts.append([h, t])
                pos_samples += 1
            else:
                print(sample['id'])
        for h in range(len(entities)):
            for t in range(len(entities)):
                if h != t and [h, t] not in hts:
                    relation = [1] + [0] * (len(docred_rel2id) - 1)
                    relations.append(relation)
                    hts.append([h, t])
                    neg_samples += 1
        assert len(relations) == len(entities) * (len(entities) - 1)

        sents = sents[:max_seq_length - 2]
        input_ids = tokenizer.convert_tokens_to_ids(sents)
        input_ids = tokenizer.build_inputs_with_special_tokens(input_ids)

        i_line += 1
        feature = {'input_ids': input_ids,
                   'entity_pos': entity_pos,
                   'labels': relations,
                   'hts': hts,
                   'text_id': sample['id'],
                   }
        features.append(feature)
    save_pkl(file_out, features)
    print("# of documents {}.".format(i_line))
    print("# of positive examples {}.".format(pos_samples))
    print("# of negative examples {}.".format(neg_samples))
    return features
