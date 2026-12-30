import warnings
warnings.filterwarnings("ignore", message=".*pynvml package is deprecated.*")


import os
import numpy as np
import torch
import tqdm
import argparse
import json
import time

from model import load_tokenizer, load_model
from data_builder import load_data
from metrics import get_roc_metrics, get_precision_recall_metrics

from ssqueezepy import ssq_cwt
# n = 1000
from wave_detect import WaveDetectWaveletTransform


def get_likelihood_sequence(logits, labels):
    assert logits.shape[0] == 1
    assert labels.shape[0] == 1
    labels = labels.unsqueeze(-1) if labels.ndim == logits.ndim - 1 else labels
    lprobs = torch.log_softmax(logits, dim=-1)
    log_likelihood = lprobs.gather(dim=-1, index=labels)
    return log_likelihood

################################ SWT_WON ################################
def get_sampling_discrepancy_frequency(logits_ref, logits_score, labels):
    assert logits_ref.shape[0] == 1
    assert logits_score.shape[0] == 1
    assert labels.shape[0] == 1
    if logits_ref.size(-1) != logits_score.size(-1):
        vocab_size = min(logits_ref.size(-1), logits_score.size(-1))
        logits_ref = logits_ref[:, :, :vocab_size]
        logits_score = logits_score[:, :, :vocab_size]

    log_likelihood_x = get_likelihood_sequence(logits_score, labels)
    swd_x = get_swt_features(log_likelihood_x.detach().cpu().numpy())
    discrepancy = swd_x
    return float(np.asarray(discrepancy).squeeze())

################################ SWT ################################
def get_swt_features(log_likelihood):
    log_likelihood = np.swapaxes(log_likelihood, 0, 2)
    log_likelihood = np.squeeze(log_likelihood, axis=-1)
    features = []
    for signal in log_likelihood:
        signal = signal - np.mean(signal)
        Tx, Wx, ssq_freqs, scales = ssq_cwt(signal, scales='log-piecewise', nv=16)
        energy = np.sum(np.abs(Tx)**2)
        features.append(-energy)        
    return np.array(features)


############################### WaveDetect ################################
@torch.no_grad()
def get_WaveDetect(logits_score,labels,attention_mask=None):
    # ------------------------------------------------------------
    # 1. Convert logits to token probabilities
    # ------------------------------------------------------------
    log_probs = torch.log_softmax(logits_score,dim=-1)
    token_log_probs = log_probs.gather(dim=-1,index=labels.unsqueeze(-1)).squeeze(-1)
    token_probs = torch.exp(token_log_probs)
    # ------------------------------------------------------------
    # 2. Apply attention mask
    # ------------------------------------------------------------
    if attention_mask is not None:
        token_probs = (token_probs * attention_mask.float())
    # ------------------------------------------------------------
    # 3. WaveDetect wavelet transformation
    # ------------------------------------------------------------
    wavelet_spectrum = WaveDetect_wavelet(token_probs,attention_mask)
    # ------------------------------------------------------------
    # 4. Compute wavelet energy
    # ------------------------------------------------------------
    energy = torch.sum(wavelet_spectrum ** 2)
    # ------------------------------------------------------------
    # 5. Normalize by sequence length
    # ------------------------------------------------------------
    if attention_mask is not None:
        length = attention_mask.sum().float()
    else:
        length = torch.tensor(token_probs.shape[1],device=token_probs.device,dtype=torch.float)

    energy = energy / length.clamp_min(1.0)
    # ------------------------------------------------------------
    # 6. Return scalar detector score
    # ------------------------------------------------------------
    score = energy
    return float(
        score.detach().cpu().item()
    )



def get_score(logits_ref, logits_score, labels, basemodel, attention_mask=None):
    assert logits_ref.shape[0] == 1
    assert logits_score.shape[0] == 1
    assert labels.shape[0] == 1


    ######################################################
    ######################################################

    mean_values_SWT = get_sampling_discrepancy_frequency(logits_ref, logits_score, labels)
    mean_values_CWT = get_WaveDetect(logits_score,labels,attention_mask=attention_mask)
    
    if basemodel == "WaveDetect":
        output_score = mean_values_CWT
    ################################################################
    else:
        output_score = mean_values_SWT

    return output_score


def experiment():
    if args.reference_model_name != args.scoring_model_name:
        reference_tokenizer = load_tokenizer(args.reference_model_name, args.dataset, args.cache_dir)
        reference_model = load_model(args.reference_model_name, args.device, args.cache_dir)
        reference_model.eval()

    data = load_data(args.dataset_file)
    n_originals = len(data["original"])

    results = []

    start_time = time.time()
    for idx in tqdm.tqdm(range(n_originals), desc="computing"):
        original_text = data["original"][idx]
        sampled_text = data["sampled"][idx]

        tokenized = scoring_tokenizer(
            original_text,
            return_tensors="pt",
            padding=True,
            return_token_type_ids=False
        ).to(args.device)

        labels = tokenized.input_ids[:, 1:]
        if labels.size(1) == 0:
            continue

        with torch.no_grad():
            logits_score = scoring_model(**tokenized).logits[:, :-1]

            if args.reference_model_name == args.scoring_model_name:
                logits_ref = logits_score
            else:
                ref_tok = reference_tokenizer(
                    original_text,
                    return_tensors="pt",
                    padding=True,
                    return_token_type_ids=False
                ).to(args.device)
                assert torch.all(ref_tok.input_ids[:, 1:] == labels)
                logits_ref = reference_model(**ref_tok).logits[:, :-1]

        #####################################################################
        #####################################################################
        original_crit = get_score(
            logits_ref,
            logits_score,
            labels,
            args.basemodel,
            attention_mask=tokenized.attention_mask[:, :-1]
        )
        #####################################################################
        #####################################################################

        tokenized = scoring_tokenizer(
            sampled_text,
            return_tensors="pt",
            padding=True,
            return_token_type_ids=False
        ).to(args.device)

        labels = tokenized.input_ids[:, 1:]
        if labels.size(1) == 0:
            continue

        with torch.no_grad():
            logits_score = scoring_model(**tokenized).logits[:, :-1]

            if args.reference_model_name == args.scoring_model_name:
                logits_ref = logits_score
            else:
                ref_tok = reference_tokenizer(
                    sampled_text,
                    return_tensors="pt",
                    padding=True,
                    return_token_type_ids=False
                ).to(args.device)
                assert torch.all(ref_tok.input_ids[:, 1:] == labels)
                logits_ref = reference_model(**ref_tok).logits[:, :-1]

        #####################################################################
        #####################################################################
        sampled_crit = get_score(
            logits_ref,
            logits_score,
            labels,
            args.basemodel,
            attention_mask=tokenized.attention_mask[:, :-1]
        )
        #####################################################################
        #####################################################################
        results.append({
            "original": original_text,
            "original_crit": original_crit,
            "sampled": sampled_text,
            "sampled_crit": sampled_crit
        })

    predictions = {
        "real": [x["original_crit"] for x in results],
        "samples": [x["sampled_crit"] for x in results],
    }

    fpr, tpr, roc_auc = get_roc_metrics(predictions["real"], predictions["samples"])
    p, r, pr_auc = get_precision_recall_metrics(predictions["real"], predictions["samples"])

    end_time = time.time()
    total_time = end_time - start_time

    name = args.basemodel
    n_samples = len(results)
    results_file = f"{args.output_file}.{name}.json"

    results_json = {
        "name": f"{name}_threshold",
        "info": {
            "n_samples": n_samples
        },
        "predictions": predictions,
        "metrics": {
            "roc_auc": roc_auc,
            "fpr": fpr,
            "tpr": tpr
        },
        "loss": 1 - pr_auc,
        "PR_AUC": pr_auc,
        "Time": total_time
    }

    os.makedirs(os.path.dirname(results_file) or ".", exist_ok=True)
    with open(results_file, "w") as fout:
        json.dump(results_json, fout)
        print(f"Results written into {results_file}")

    print(f"ROC AUC: {roc_auc:.4f}")
    print(f"PR AUC: {pr_auc:.4f}")
    print(f"cost of time：{total_time:4f}")

    return roc_auc


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_file", type=str, default="data_test/pubmed")
    parser.add_argument("--dataset", type=str, default="pubmed")
    parser.add_argument("--dataset_file", type=str, default="data_test/pubmed_gpt-4")
    parser.add_argument("--reference_model_name", type=str, default="gpt2")
    parser.add_argument("--scoring_model_name", type=str, default="gpt-neo-2.7B")
    parser.add_argument("--basemodel", type=str, default="standalone")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--cache_dir", type=str, default="../cache")
    args = parser.parse_args()

    args.device = "cuda" if torch.cuda.is_available() else "cpu"
    # ============================================================
    # WaveDetect zero-shot wavelet transform
    # ============================================================
    WaveDetect_wavelet = WaveDetectWaveletTransform(wavelet="morl",num_scales=16,kernel_size=128).to(args.device)
    WaveDetect_wavelet.eval()

    scoring_tokenizer = load_tokenizer(args.scoring_model_name, args.dataset, args.cache_dir)
    scoring_model = load_model(args.scoring_model_name, args.device, args.cache_dir)
    scoring_model.eval()


    experiment()


