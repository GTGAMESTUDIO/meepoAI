from flask import Flask, render_template, request, jsonify
import torch
import json
import sys
sys.path.append("../model")

from recommender_all_features import (
    Vocab, BodyVocab, PerOpponentRecommender, recommend
)

app = Flask(__name__)

# ------------------------------
# LOAD MODEL + VOCAB
# ------------------------------
CKPT_PATH = "ckpt_epoch_12.pth"
ckpt = torch.load(CKPT_PATH, map_location="cpu")

def load_vocab_from_stoi(stoi):
    v = Vocab()
    v.stoi = stoi
    v.itos = {i: tok for tok, i in stoi.items()}
    return v

def load_body_vocab_from_stoi(stoi):
    v = BodyVocab()
    v.stoi = stoi
    v.itos = {i: tok for tok, i in stoi.items()}
    return v

ability_vocab = load_vocab_from_stoi(ckpt["ability_vocab"])
body_vocab = load_body_vocab_from_stoi(ckpt["body_vocab"])

model = PerOpponentRecommender(
    vocab_size=len(ability_vocab.stoi),
    body_vocab_size=len(body_vocab.stoi),
    emb_dim=96,
    rnn_hidden=192,
    body_emb_dim=32,
    opp_body_emb_dim=32,
    opp_abil_fc_dim=64,
    att_dim=64,
    dropout=0.25
)
model.load_state_dict(ckpt["model_state"])
model.eval()

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

# ------------------------------
# ROUTES
# ------------------------------

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/recommend", methods=["POST"])
def api_recommend():
    data = request.json

    my_body = data["my_body"]
    my_picks = data["my_picks"]
    offered = data["offered"]
    opponents = data["opponents"]

    best, scores = recommend(
        model,
        ability_vocab,
        body_vocab,
        past_picks=my_picks,
        opponents=opponents,
        offered=offered,
        my_body=my_body,
        device=device
    )

    # Convert scores dict to sorted list
    sorted_scores = sorted(scores.items(), key=lambda x: -x[1])[:10]

    return jsonify({
        "best": best,
        "scores": [
            {"ability": a, "score": float(s)}
            for a, s in sorted_scores
        ]
    })

if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
