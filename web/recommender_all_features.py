#!/usr/bin/env python3
# recommender_all_features.py
"""
Полный тренеровочный скрипт с per-opponent encoding и attention.
Требования: torch, tqdm
"""
import json
import ast
import random
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# --------------------------
# Parsing utilities
# --------------------------
def parse_list_field(val):
    """Парсит поля abilities/offered, которые могут быть строкой '["a","b"]' или уже списком."""
    if val is None:
        return []
    if isinstance(val, list):
        return val
    if isinstance(val, str):
        s = val.strip()
        if s == "[]":
            return []
        try:
            return ast.literal_eval(s)
        except Exception:
            # попытка простого разбора через запятую (fallback)
            try:
                inner = s.strip('[] ')
                parts = [p.strip().strip('"').strip("'") for p in inner.split(",") if p.strip()]
                return parts
            except Exception:
                return []
    return []

def load_games_from_file(path: str) -> Dict[str, List[Dict[str,Any]]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    # Normalize per player
    for gid, players in data.items():
        for p in players:
            p["abilities_list"] = parse_list_field(p.get("abilities", []))
            # offered_history can be either per-step (list with same length as abilities_list) or absent
            if "offered_history" in p:
                p["offered_history"] = [parse_list_field(x) for x in p.get("offered_history", [])]
            elif "offered" in p:
                # some formats might have single offered field (not per-step)
                p["offered_history"] = parse_list_field(p.get("offered", []))
            else:
                p["offered_history"] = None
            # opponent bodies: not in input per-player; we'll collect per-game
            if "body_name" not in p or p["body_name"] is None:
                p["body_name"] = "<unk>"
    return data

# --------------------------
# Vocabs
# --------------------------
class Vocab:
    def __init__(self):
        self.stoi = {"<pad>": 0, "<unk>": 1}
        self.itos = {0: "<pad>", 1: "<unk>"}
    def add(self, token: str):
        if token not in self.stoi:
            idx = len(self.stoi)
            self.stoi[token] = idx
            self.itos[idx] = token
    def encode(self, token: str) -> int:
        return self.stoi.get(token, self.stoi["<unk>"])
    def decode(self, idx: int) -> str:
        return self.itos.get(idx, "<unk>")
    def __len__(self):
        return len(self.stoi)

class BodyVocab:
    def __init__(self):
        self.stoi = {"<pad>":0, "<unk>": 1}
        self.itos = {0:"<pad>", 1:"<unk>"}
    def add(self, token: str):
        if token not in self.stoi:
            idx = len(self.stoi)
            self.stoi[token] = idx
            self.itos[idx] = token
    def encode(self, token: str) -> int:
        return self.stoi.get(token, self.stoi["<unk>"])
    def decode(self, idx: int) -> str:
        return self.itos.get(idx, "<unk>")
    def __len__(self):
        return len(self.stoi)

# --------------------------
# Build N-perspective samples
# --------------------------
def build_samples_from_games(games: Dict[str, List[Dict[str,Any]]],
                             ability_vocab: Vocab,
                             body_vocab: BodyVocab) -> List[Dict[str,Any]]:
    """
    Для каждой игры и для каждого игрока формируем сэмплы:
      для каждого шага t (t from 1..len(seq)-1) -> input: seq[:t], my_body, opponents: list of (body, abilities)
      label = seq[t]
      offered = offered_history[t] (если есть)
    """
    samples = []
    for gid, players in games.items():
        # Precompute list of (body, abilities) for all players in the game
        player_bodies = [p.get("body_name", "<unk>") for p in players]
        player_abilities = [p.get("abilities_list", []) for p in players]
        # register bodies and abilities into vocabs
        for body in player_bodies:
            body_vocab.add(body)
        for abil_list in player_abilities:
            for a in abil_list:
                ability_vocab.add(a)
        # Now per player produce samples
        for i, p in enumerate(players):
            seq = p.get("abilities_list", []) or []
            if len(seq) < 2:
                continue
            my_body = p.get("body_name", "<unk>")
            offered_history = p.get("offered_history", None)
            # opponents: list of dicts with body and abilities
            opponents = []
            for j, other in enumerate(players):
                if j == i:
                    continue
                opponents.append({
                    "body": player_bodies[j],
                    "abilities": player_abilities[j]
                })
            # generate per-step samples
            for t in range(1, len(seq)):
                input_seq = seq[:t]
                label = seq[t]
                offered = None
                if isinstance(offered_history, list) and len(offered_history) == len(seq):
                    offered = offered_history[t]
                samples.append({
                    "input_seq": input_seq,
                    "label": label,
                    "my_body": my_body,
                    "opponents": opponents,  # list of dicts
                    "offered": offered
                })
    return samples

# --------------------------
# Dataset & collate (with per-opponent structure)
# --------------------------
class AbilityPerOpponentDataset(Dataset):
    def __init__(self, samples: List[Dict[str,Any]], ability_vocab: Vocab, body_vocab: BodyVocab,
                 max_hist_len=16, max_opp=9, max_opp_abil_len=8):
        self.samples = samples
        self.ability_vocab = ability_vocab
        self.body_vocab = body_vocab
        self.max_hist_len = max_hist_len
        self.max_opp = max_opp
        self.max_opp_abil_len = max_opp_abil_len
    def __len__(self):
        return len(self.samples)
    def __getitem__(self, idx):
        s = self.samples[idx]
        seq = s["input_seq"][-self.max_hist_len:]
        seq_ids = [self.ability_vocab.encode(x) for x in seq]
        label = self.ability_vocab.encode(s["label"])
        my_body_id = self.body_vocab.encode(s["my_body"])
        # opponents: up to max_opp opponents; for each opponent collect up to max_opp_abil_len ability ids
        opps = s["opponents"][:self.max_opp]
        opp_bodies = [self.body_vocab.encode(o["body"]) for o in opps]
        opp_abils = []
        for o in opps:
            a_list = o.get("abilities", [])[:self.max_opp_abil_len]
            opp_abils.append([self.ability_vocab.encode(x) for x in a_list])
        # pad internal lists to lengths
        # encode offered (if present)
        offered_ids = None
        if s.get("offered"):
            offered_ids = [self.ability_vocab.encode(x) for x in s["offered"]]
        return {
            "seq_ids": torch.tensor(seq_ids, dtype=torch.long),
            "label": torch.tensor(label, dtype=torch.long),
            "my_body": torch.tensor(my_body_id, dtype=torch.long),
            "opp_bodies": opp_bodies,          # list[int]
            "opp_abils": opp_abils,            # list[list[int]]
            "offered_ids": torch.tensor(offered_ids, dtype=torch.long) if offered_ids else None
        }

def collate_fn(batch):
    B = len(batch)
    # sequence padding (right-align: recent tokens at end)
    seq_lens = [b["seq_ids"].size(0) for b in batch]
    max_seq = max(seq_lens) if seq_lens else 0
    seq_pad = torch.zeros(B, max_seq, dtype=torch.long)
    seq_mask = torch.zeros(B, max_seq, dtype=torch.bool)
    for i, b in enumerate(batch):
        s = b["seq_ids"]
        if s.numel() == 0:
            continue
        seq_pad[i, -s.size(0):] = s
        seq_mask[i, -s.size(0):] = True
    labels = torch.stack([b["label"] for b in batch])
    bodies = torch.stack([b["my_body"] for b in batch])
    # opponents: variable number per sample
    max_opp = max(len(b["opp_bodies"]) for b in batch) if batch else 0
    max_opp = min(max_opp, 9)  # safeguard (same as dataset max_opp)
    # max opp ability length
    max_opp_abil_len = 0
    for b in batch:
        for ab in b["opp_abils"]:
            max_opp_abil_len = max(max_opp_abil_len, len(ab))
    max_opp_abil_len = min(max_opp_abil_len, 8)
    # create tensors: opp_bodies (B, max_opp), opp_abils (B, max_opp, max_opp_abil_len)
    opp_bodies = torch.zeros(B, max_opp, dtype=torch.long)
    opp_body_mask = torch.zeros(B, max_opp, dtype=torch.bool)
    opp_abils = torch.zeros(B, max_opp, max_opp_abil_len, dtype=torch.long)
    opp_abils_mask = torch.zeros(B, max_opp, max_opp_abil_len, dtype=torch.bool)
    for i, b in enumerate(batch):
        for j in range(min(len(b["opp_bodies"]), max_opp)):
            opp_bodies[i, j] = b["opp_bodies"][j]
            opp_body_mask[i, j] = True
            abil_list = b["opp_abils"][j]
            for k in range(min(len(abil_list), max_opp_abil_len)):
                opp_abils[i, j, k] = abil_list[k]
                opp_abils_mask[i, j, k] = True
    # offered: keep list of tensors / None (on CPU)
    offered = [b["offered_ids"] for b in batch]
    return {
        "seq": seq_pad,
        "seq_mask": seq_mask,
        "label": labels,
        "body": bodies,
        "opp_bodies": opp_bodies,
        "opp_body_mask": opp_body_mask,
        "opp_abils": opp_abils,
        "opp_abils_mask": opp_abils_mask,
        "offered": offered
    }

# --------------------------
# Model: per-opponent encoder + attention
# --------------------------
class PerOpponentRecommender(nn.Module):
    def __init__(self,
                 vocab_size: int,
                 body_vocab_size: int,
                 emb_dim: int = 96,
                 rnn_hidden: int = 192,
                 body_emb_dim: int = 32,
                 opp_body_emb_dim: int = 32,
                 opp_abil_fc_dim: int = 64,
                 att_dim: int = 64,
                 dropout: float = 0.25):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.body_emb = nn.Embedding(body_vocab_size, body_emb_dim, padding_idx=0)
        self.opp_body_emb = nn.Embedding(body_vocab_size, opp_body_emb_dim, padding_idx=0)

        # GRU for history
        self.rnn = nn.GRU(emb_dim, rnn_hidden, batch_first=True)

        # per-opponent MLP: combine opponent abilities (avg emb) + opp body emb -> opp_repr
        self.opp_abil_fc = nn.Sequential(
            nn.Linear(emb_dim, opp_abil_fc_dim),
            nn.ReLU()
        )
        self.opp_body_fc = nn.Sequential(
            nn.Linear(opp_body_emb_dim, opp_abil_fc_dim),
            nn.ReLU()
        )
        self.opp_combine = nn.Sequential(
            nn.Linear(opp_abil_fc_dim, opp_abil_fc_dim),
            nn.ReLU()
        )

        # attention: query from history state; keys are opp_repr
        self.query_proj = nn.Linear(rnn_hidden, att_dim)
        self.key_proj = nn.Linear(opp_abil_fc_dim, att_dim)

        # final MLP
        final_in = rnn_hidden + opp_abil_fc_dim + body_emb_dim
        self.final = nn.Sequential(
            nn.Linear(final_in, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, vocab_size)
        )

    def forward(self, seq, seq_mask, opp_abils, opp_abils_mask, opp_bodies, opp_body_mask, my_body):
        """
        seq: (B, L)
        seq_mask: (B, L) bool
        opp_abils: (B, O, K)
        opp_abils_mask: (B, O, K) bool
        opp_bodies: (B, O)
        opp_body_mask: (B, O) bool
        my_body: (B,)
        returns logits (B, V)
        """
        B, L = seq.shape
        device = seq.device
        seq_emb = self.emb(seq)  # (B,L,emb)
        # run GRU over padded sequence (recent tokens are at end)
        out, h = self.rnn(seq_emb)  # h: (1,B,hidden)
        hist = h.squeeze(0)  # (B, hidden)

        # per-opponent: average ability embeddings per opponent (mask-aware)
        B, O, K = opp_abils.shape
        opp_abils_flat = opp_abils.view(B * O, K)  # (B*O, K)
        opp_abils_mask_flat = opp_abils_mask.view(B * O, K).unsqueeze(-1)  # (B*O, K,1)
        opp_abils_emb = self.emb(opp_abils_flat)  # (B*O, K, emb)
        # masked sum and mean
        opp_sum = (opp_abils_emb * opp_abils_mask_flat).sum(dim=1)  # (B*O, emb)
        denom = opp_abils_mask_flat.sum(dim=1).clamp(min=1).float()  # (B*O,1)
        opp_mean = opp_sum / denom  # (B*O, emb)
        # project abil mean
        opp_abil_feat = self.opp_abil_fc(opp_mean)  # (B*O, opp_abil_fc_dim)

        # opponent body embedding
        opp_bodies_flat = opp_bodies.view(B * O)  # (B*O,)
        opp_body_emb = self.opp_body_emb(opp_bodies_flat)  # (B*O, opp_body_emb_dim)
        opp_body_feat = self.opp_body_fc(opp_body_emb)  # (B*O, opp_abil_fc_dim)

        # combine ability + body features per opponent
        opp_feat = self.opp_combine(opp_abil_feat + opp_body_feat)  # (B*O, dim)
        opp_feat = opp_feat.view(B, O, -1)  # (B, O, dim)

        # attention: compute query from hist, keys from opp_feat
        query = self.query_proj(hist).unsqueeze(1)  # (B,1,att_dim)
        keys = self.key_proj(opp_feat)              # (B,O,att_dim)
        scores = (query * keys).sum(dim=-1) / (keys.shape[-1] ** 0.5)  # (B,O)
        # mask out padded opponents
        scores = scores.masked_fill(~opp_body_mask, float("-inf"))
        attn = F.softmax(scores, dim=1)  # (B,O)
        attn = attn.unsqueeze(-1)  # (B,O,1)
        # weighted sum
        enemy_context = (opp_feat * attn).sum(dim=1)  # (B, dim)

        # my body embed
        my_body_vec = self.body_emb(my_body)  # (B, body_emb_dim)

        # concat
        cat = torch.cat([hist, enemy_context, my_body_vec], dim=1)  # (B, final_in)
        logits = self.final(cat)  # (B, V)
        return logits

# --------------------------
# Loss with optional masking
# --------------------------
def masked_cross_entropy_loss_batch(logits: torch.Tensor, labels: torch.Tensor, offered_list: List[Optional[torch.Tensor]]):
    """
    logits: (B, V)
    labels: (B,)
    offered_list: python list of length B: either None or a 1D tensor (candidate ids)
    returns mean loss
    """
    B, V = logits.shape
    device = logits.device
    losses = []
    for i in range(B):
        li = offered_list[i]
        logit_i = logits[i].unsqueeze(0)  # (1,V)
        label_i = labels[i].unsqueeze(0)   # (1,)
        if isinstance(li, torch.Tensor):
            cand = li.to(device)
            if cand.numel() == 0:
                loss_i = F.cross_entropy(logit_i, label_i)
            else:
                # take logits only for candidates
                cand_logits = logit_i[0, cand]  # (C,)
                # check if label is among candidates
                label_id = label_i.item()
                matches = (cand == label_id).nonzero(as_tuple=False)
                if matches.numel() > 0:
                    target_idx = matches[0,0].unsqueeze(0)
                    loss_i = F.cross_entropy(cand_logits.unsqueeze(0), target_idx)
                else:
                    # label wasn't in offered (data corruption) -> fallback to full CE
                    loss_i = F.cross_entropy(logit_i, label_i)
        else:
            loss_i = F.cross_entropy(logit_i, label_i)
        losses.append(loss_i)
    return torch.stack(losses).mean()

# --------------------------
# Evaluate & recommend
# --------------------------
def evaluate(model: nn.Module, loader: DataLoader, device: str, topk:int=3):
    model.eval()
    hits1 = 0
    hitsk = 0
    total = 0
    with torch.no_grad():
        for batch in loader:
            seq = batch["seq"].to(device)
            seq_mask = batch["seq_mask"].to(device)
            opp_abils = batch["opp_abils"].to(device)
            opp_abils_mask = batch["opp_abils_mask"].to(device)
            opp_bodies = batch["opp_bodies"].to(device)
            opp_body_mask = batch["opp_body_mask"].to(device)
            body = batch["body"].to(device)
            labels = batch["label"].to(device)

            logits = model(seq, seq_mask, opp_abils, opp_abils_mask, opp_bodies, opp_body_mask, body)
            topk_idx = torch.topk(logits, k=topk, dim=1).indices  # (B,topk)
            for i in range(logits.size(0)):
                lbl = labels[i].item()
                topk_list = topk_idx[i].tolist()
                if topk_list[0] == lbl:
                    hits1 += 1
                if lbl in topk_list:
                    hitsk += 1
                total += 1
    return {"hit@1": hits1 / max(1,total), f"hit@{topk}": hitsk / max(1,total), "total": total}

@torch.no_grad()
def recommend(model: nn.Module, ability_vocab: Vocab, body_vocab: BodyVocab,
              past_picks: List[str], opponents: List[Dict[str,Any]],
              offered: List[str], my_body: str, device: str = "cpu"):
    """
    opponents: list of dicts {"body":str, "abilities":[str,...]} ordered
    """
    model.to(device)
    model.eval()
    seq_ids = [ability_vocab.encode(x) for x in past_picks]
    seq_tensor = torch.tensor([seq_ids], dtype=torch.long, device=device)
    seq_mask = (seq_tensor != 0)
    # opponents pad to max 9, opp ability pad to 8
    max_opp = 9
    max_abil = 8
    opp_bodies = []
    opp_abils = []
    opp_abils_mask = []
    for opp in opponents[:max_opp]:
        opp_bodies.append(body_vocab.encode(opp.get("body", "<unk>")))
        abil_ids = [ability_vocab.encode(x) for x in opp.get("abilities", [])[:max_abil]]
        padded = abil_ids + [0] * (max_abil - len(abil_ids))
        opp_abils.append(padded)
        mask = [1]*len(abil_ids) + [0]*(max_abil - len(abil_ids))
        opp_abils_mask.append(mask)
    # pad opponents if fewer than max_opp
    while len(opp_bodies) < max_opp:
        opp_bodies.append(0)
        opp_abils.append([0]*max_abil)
        opp_abils_mask.append([0]*max_abil)
    opp_bodies_t = torch.tensor([opp_bodies], dtype=torch.long, device=device)
    opp_abils_t = torch.tensor([opp_abils], dtype=torch.long, device=device)
    opp_abils_mask_t = torch.tensor([opp_abils_mask], dtype=torch.bool, device=device)
    opp_body_mask_t = (opp_bodies_t != 0)
    my_body_id = body_vocab.encode(my_body)
    my_body_t = torch.tensor([my_body_id], dtype=torch.long, device=device)

    logits = model(seq_tensor, seq_mask, opp_abils_t, opp_abils_mask_t, opp_bodies_t, opp_body_mask_t, my_body_t).squeeze(0)
    offered_ids = [ability_vocab.encode(x) for x in offered]
    scores = {offered[i]: float(logits[offered_ids[i]].item()) for i in range(len(offered))}
    best = max(scores.items(), key=lambda kv: kv[1])
    return best, scores

# --------------------------
# Training pipeline
# --------------------------
def train_pipeline(data_path: str,
                   epochs: int = 12,
                   batch_size: int = 256,
                   lr: float = 7e-4,
                   max_hist_len: int = 16,
                   device: Optional[str] = None,
                   save_dir: Optional[str] = "checkpoints",
                   seed: int = 42):
    random.seed(seed)
    torch.manual_seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    games = load_games_from_file(data_path)
    ability_vocab = Vocab()
    body_vocab = BodyVocab()
    print("Building samples ...")
    samples = build_samples_from_games(games, ability_vocab, body_vocab)
    print(f"Samples: {len(samples)}, ability_vocab: {len(ability_vocab)}, body_vocab: {len(body_vocab)}")
    if len(samples) == 0:
        raise RuntimeError("No samples created. Check input format and abilities ordering.")

    random.shuffle(samples)
    split = int(0.8 * len(samples))
    train_s = samples[:split]
    val_s = samples[split:]

    train_ds = AbilityPerOpponentDataset(train_s, ability_vocab, body_vocab, max_hist_len=max_hist_len)
    val_ds = AbilityPerOpponentDataset(val_s, ability_vocab, body_vocab, max_hist_len=max_hist_len)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn, num_workers=2)

    # model hyperparams tuned for ~20k games
    model = PerOpponentRecommender(
        vocab_size=len(ability_vocab),
        body_vocab_size=len(body_vocab),
        emb_dim=96,
        rnn_hidden=192,
        body_emb_dim=32,
        opp_body_emb_dim=32,
        opp_abil_fc_dim=64,
        att_dim=64,
        dropout=0.25
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    best_hit1 = 0.0
    save_dir_p = Path(save_dir)
    save_dir_p.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs+1):
        model.train()
        running_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}")
        for batch in pbar:
            seq = batch["seq"].to(device)
            seq_mask = batch["seq_mask"].to(device)
            opp_abils = batch["opp_abils"].to(device)
            opp_abils_mask = batch["opp_abils_mask"].to(device)
            opp_bodies = batch["opp_bodies"].to(device)
            opp_body_mask = batch["opp_body_mask"].to(device)
            body = batch["body"].to(device)
            labels = batch["label"].to(device)
            offered = batch["offered"]

            logits = model(seq, seq_mask, opp_abils, opp_abils_mask, opp_bodies, opp_body_mask, body)
            loss = masked_cross_entropy_loss_batch(logits, labels, offered)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            running_loss += loss.item() * seq.size(0)
            pbar.set_postfix(loss=loss.item())
        avg_loss = running_loss / len(train_loader.dataset)
        print(f"Epoch {epoch} avg train loss: {avg_loss:.4f}")

        # validate
        metrics = evaluate(model, val_loader, device=device, topk=3)
        print(f"Val hit@1: {metrics['hit@1']:.4f} hit@3: {metrics['hit@3']:.4f} samples: {metrics['total']}")

        # save current and best
        ckpt = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "ability_vocab": ability_vocab.stoi,
            "body_vocab": body_vocab.stoi
        }
        torch.save(ckpt, save_dir_p / f"ckpt_epoch_{epoch}.pth")
        print(f"Saved checkpoint epoch {epoch}")
        if metrics["hit@1"] > best_hit1:
            best_hit1 = metrics["hit@1"]
            torch.save(ckpt, save_dir_p / f"best_model.pth")
            print(f"New best model saved (hit@1={best_hit1:.4f})")

    return model, ability_vocab, body_vocab

# --------------------------
# CLI
# --------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True, help="Path to JSON data (game_id -> list of players).")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=7e-4)
    parser.add_argument("--max_hist_len", type=int, default=16)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--save", type=str, default="checkpoints")
    args = parser.parse_args()

    model, ability_vocab, body_vocab = train_pipeline(
        data_path=args.data,
        epochs=args.epochs,
        batch_size=args.batch,
        lr=args.lr,
        max_hist_len=args.max_hist_len,
        device=args.device,
        save_dir=args.save
    )

    # краткий демонстрационный пример рекомендации (возьмём первый матч/первого игрока)
    games = load_games_from_file(args.data)
    first_game = next(iter(games.values()))
    player = first_game[0]
    past = player.get("abilities_list", [])[:5]
    my_body = player.get("body_name", "<unk>")
    opponents = []
    for other in first_game[1:]:
        opponents.append({"body": other.get("body_name", "<unk>"), "abilities": other.get("abilities_list", [])})
    # make some offered candidates (if not present)
    offered = []
    if player.get("offered_history") and isinstance(player["offered_history"], list) and len(player["offered_history"])>1:
        offered = player["offered_history"][1]
    if not offered:
        # take some top from vocab (non-zero)
        offered = [k for k,v in list(ability_vocab.stoi.items())[:6] if v>1]
        if len(offered) < 3:
            offered = ["<unk>", "<unk>", "<unk>"]
    best, scores = recommend(model, ability_vocab, body_vocab, past_picks=past, opponents=opponents, offered=offered, my_body=my_body, device=args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print("Demo recommend:")
    print("past:", past)
    print("my_body:", my_body)
    print("offered:", offered)
    print("best:", best)
    print("scores:", scores)

if __name__ == "__main__":
    main()

