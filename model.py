import torch
import torch.nn as nn
from opt_einsum import contract
from sympy.physics.vector.tests.test_printing import alpha

from long_seq import process_long_input
import torch.nn.functional as F
import json



class DocREModel(nn.Module):
    def __init__(self, args, config, model, emb_size=768, block_size=64, num_labels=-1):
        super().__init__()
        self.config = config
        self.model = model
        self.args = args
        self.hidden_size = config.hidden_size
        self.max=0
        if args.loss_fn == "AFL":
            from loss_AFL import AFLoss
            self.loss_fnt = AFLoss(gamma_pos=args.gamma_pos, gamma_neg=args.gamma_neg, )
        elif args.loss_fn == "PEMSCL":
            from loss_PEMSCL import PMTEMloss, MLLTRSCLloss

            self.loss_fnt = PMTEMloss(args.lambda_1, args.lambda_2)
            self.SCL_loss = MLLTRSCLloss(tau=args.tau, tau_base=args.tau_base)
            self.lambda_3 = args.lambda_3
        elif args.loss_fn == "NCRL":
            from NCRL import NCRLoss
            self.loss_fnt = NCRLoss(args.lambda_1, args.lambda_2)
        else:
            from loss_ATL import ATLoss
            self.loss_fnt = ATLoss()

        self.head_extractor = nn.Linear(2 * config.hidden_size, emb_size)
        self.tail_extractor = nn.Linear(2 * config.hidden_size, emb_size)
        self.bilinear = nn.Linear(emb_size * block_size, config.num_labels)
        self.p_linear = nn.Linear(emb_size * block_size, config.num_labels)
        self.emb_size = emb_size
        self.block_size = block_size
        self.num_labels = num_labels

    def encode(self, input_ids, attention_mask):
        config = self.config
        if config.transformer_type == "bert":
            start_tokens = [config.cls_token_id]
            end_tokens = [config.sep_token_id]
        elif config.transformer_type == "roberta":
            start_tokens = [config.cls_token_id]
            end_tokens = [config.sep_token_id, config.sep_token_id]
        elif config.transformer_type == "xml":
            start_tokens = [config.cls_token_id]
            end_tokens = [config.sep_token_id]
        # if is_freeze:
        #     freeze(self.model)
        # else:
        #     unfreeze(self.model)
        sequence_output, attention = process_long_input(self.model, input_ids, attention_mask, start_tokens, end_tokens)
        return sequence_output, attention

    def get_hrt(self, sequence_output, attention, entity_pos, hts):
        offset = 1 if self.config.transformer_type in ["bert", "roberta"] else 0
        n, h, _, c = attention.size()
        hss, tss, rss = [], [], []
        for i in range(len(entity_pos)):
            entity_embs, entity_atts = [], []
            for e in entity_pos[i]:
                if len(e) > 1:
                    e_emb, e_att = [], []
                    for start, end in e:
                        if start + offset < c:
                            # In case the entity mention is truncated due to limited max seq length.
                            e_emb.append(sequence_output[i, start + offset])
                            e_att.append(attention[i, :, start + offset])
                    if len(e_emb) > 0:
                        e_emb = torch.logsumexp(torch.stack(e_emb, dim=0), dim=0)
                        e_att = torch.stack(e_att, dim=0).mean(0)
                    else:
                        e_emb = torch.zeros(self.config.hidden_size).to(sequence_output)
                        e_att = torch.zeros(h, c).to(attention)
                else:
                    start, end = e[0]
                    if start + offset < c:
                        e_emb = sequence_output[i, start + offset]
                        e_att = attention[i, :, start + offset]
                    else:
                        e_emb = torch.zeros(self.config.hidden_size).to(sequence_output)
                        e_att = torch.zeros(h, c).to(attention)
                entity_embs.append(e_emb)
                entity_atts.append(e_att)

            entity_embs = torch.stack(entity_embs, dim=0)  # [n_e, d]
            entity_atts = torch.stack(entity_atts, dim=0)  # [n_e, h, seq_len]

            ht_i = torch.LongTensor(hts[i]).to(sequence_output.device)
            hs = torch.index_select(entity_embs, 0, ht_i[:, 0])
            ts = torch.index_select(entity_embs, 0, ht_i[:, 1])

            h_att = torch.index_select(entity_atts, 0, ht_i[:, 0])
            t_att = torch.index_select(entity_atts, 0, ht_i[:, 1])
            ht_att = (h_att * t_att).mean(1)
            ht_att = ht_att / (ht_att.sum(1, keepdim=True) + 1e-5)
            rs = contract("ld,rl->rd", sequence_output[i], ht_att)
            hss.append(hs)
            tss.append(ts)
            rss.append(rs)
        hss = torch.cat(hss, dim=0)
        tss = torch.cat(tss, dim=0)
        rss = torch.cat(rss, dim=0)
        return hss, rss, tss

    def get_logits(self, input_ids, attention_mask, entity_pos, hts):

        sequence_output, attention = self.encode(input_ids, attention_mask)
        hs, rs, ts = self.get_hrt(sequence_output, attention, entity_pos, hts)

        hs = torch.tanh(self.head_extractor(torch.cat([hs, rs], dim=1)))
        ts = torch.tanh(self.tail_extractor(torch.cat([ts, rs], dim=1)))
        b1 = hs.view(-1, self.emb_size // self.block_size, self.block_size)
        b2 = ts.view(-1, self.emb_size // self.block_size, self.block_size)
        bl = (b1.unsqueeze(3) * b2.unsqueeze(2)).view(-1, self.emb_size * self.block_size)
        logits = self.bilinear(bl)
        return logits, sequence_output, bl

    def get_loss(self, logits, labels, sequence_output, bl):
        output = (self.loss_fnt.get_label(logits, num_labels=self.num_labels),)
        if labels is not None:
            labels = [torch.tensor(label) for label in labels]
            labels = torch.cat(labels, dim=0).to(logits)
            loss = self.loss_fnt(logits.float(), labels.float())
            if self.args.loss_fn == "PEMSCL":
                scl_loss = self.SCL_loss(F.normalize(bl, dim=-1), labels)
                loss = loss + scl_loss * self.lambda_3
            output = (loss.to(sequence_output),) + output

        return output

    def forward(self,
                input_ids=None,
                attention_mask=None,
                labels=None,
                entity_pos=None,
                hts=None,
                instance_mask=None,
                counter_mask_input_ids=None,
                counter_mask_mask=None,
                entity_name_pos=None,
                freq_mask_input_ids=None,
                freq_mask_mask=None,
                title=None
                ):

        logits_all, sequence_output_all, bl_all = self.get_logits(input_ids, attention_mask, entity_pos, hts)
        logits_e_n, sequence_output_e_n, bl_e_n = self.get_logits(counter_mask_input_ids, counter_mask_mask, entity_pos,
                                                                  hts)
        cos_sim = F.cosine_similarity(logits_e_n, logits_all,dim=0)

        if labels is not None:
            cos_sim = cos_sim.mean()
            output_e_n = self.get_loss(logits_e_n, labels, sequence_output_e_n, bl_e_n)
            output_all = self.get_loss(logits_all, labels, sequence_output_all, bl_all)
            loss = output_all[0] + (1-cos_sim) * output_e_n[0]+1-cos_sim
            output = (loss, output_all[1], output_all[0])
        else:
            logits_all = logits_all - (1-cos_sim)* logits_e_n

            output = self.get_loss(logits_all, labels, sequence_output_all, bl_all)

        return output
