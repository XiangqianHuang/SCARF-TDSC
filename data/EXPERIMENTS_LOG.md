# Experiments Log

MLP (L=24 baseline)
Train command:
`uv run python train_inverter_mlp.py --idx openwebtext_200m_idx.npy --val openwebtext_200m_val.npy --dataset vietgpt/openwebtext_en --model openai/gpt-oss-20b --seq-len 32 --max-tokens 200000000 --batch-size 512 --steps 20000 --save-every 2000 --out inverter_mlp.pt --wandb --wandb-project expert-inversion --wandb-run-name inverter-mlp`
Eval command:
`uv run python eval_inverter_mlp.py --idx openwebtext_200m_idx.npy --val openwebtext_200m_val.npy --dataset vietgpt/openwebtext_en --model openai/gpt-oss-20b --seq-len 32 --max-tokens 200000000 --sample-tokens 200000 --batch-size 1024 --topk 1,5,10 --checkpoint inverter_mlp.pt --hard-exit`
Result (200k tokens): top1=0.4005, top5=0.6733, top10=0.7796

MLP (L=5)
Train command:
`uv run python train_inverter_mlp.py --idx openwebtext_200m_idx.npy --val openwebtext_200m_val.npy --dataset vietgpt/openwebtext_en --model openai/gpt-oss-20b --seq-len 32 --layers 5 --max-tokens 200000000 --batch-size 512 --steps 20000 --save-every 2000 --out inverter_mlp_l5.pt --wandb --wandb-project expert-inversion --wandb-run-name inverter-mlp-l5`
Eval command:
`uv run python eval_inverter_mlp.py --idx openwebtext_200m_idx.npy --val openwebtext_200m_val.npy --dataset vietgpt/openwebtext_en --model openai/gpt-oss-20b --seq-len 32 --layers 5 --max-tokens 200000000 --sample-tokens 200000 --batch-size 1024 --topk 1,5,10 --checkpoint inverter_mlp_l5.pt --hard-exit`
Result (200k tokens): top1=0.581785, top5=0.769105, top10=0.81428

MLP (L=5, 50k steps)
Train command:
`uv run python train_inverter_mlp.py --idx openwebtext_200m_idx.npy --val openwebtext_200m_val.npy --dataset vietgpt/openwebtext_en --model openai/gpt-oss-20b --seq-len 32 --layers 5 --max-tokens 200000000 --batch-size 512 --steps 50000 --save-every 5000 --out inverter_mlp_l5_50k.pt --wandb --wandb-project expert-inversion --wandb-run-name inverter-mlp-l5-50k`
Eval command:
`uv run python eval_inverter_mlp.py --idx openwebtext_200m_idx.npy --val openwebtext_200m_val.npy --dataset vietgpt/openwebtext_en --model openai/gpt-oss-20b --seq-len 32 --layers 5 --max-tokens 200000000 --sample-tokens 200000 --batch-size 1024 --topk 1,5,10 --checkpoint inverter_mlp_l5_50k.pt --hard-exit`
Result (200k tokens): top1=0.631435, top5=0.80274, top10=0.842735

Transformer v2 small (L=5, d_model=512, n_layer=4, n_head=8, d_ff=1536)
Train command:
`uv run python v2/train_inverter_v2.py --idx openwebtext_200m_idx.npy --val openwebtext_200m_val.npy --dataset vietgpt/openwebtext_en --model openai/gpt-oss-20b --seq-len 32 --layers 5 --batch-size 8 --steps 5000 --out /tmp/inverter_v2_smoke_small.pt --layer-gating --logit-softcap 30 --d-model 512 --n-layer 4 --n-head 8 --d-ff 1536 --adam-lr 3e-4 --muon-lr-factor 4.0 --warmup-ratio 0.01 --warmdown-ratio 0.20 --attn-impl flash --compile`
Eval command:
`uv run python v2/eval_inverter_v2.py --idx openwebtext_200m_idx.npy --val openwebtext_200m_val.npy --dataset vietgpt/openwebtext_en --model openai/gpt-oss-20b --seq-len 32 --layers 5 --max-tokens 200000000 --sample-tokens 200000 --batch-size 8 --topk 1,5,10 --checkpoint /tmp/inverter_v2_smoke_small.pt --d-model 512 --n-layer 4 --n-head 8 --d-ff 1536 --logit-softcap 30 --layer-gating --attn-impl flash`
Result (200k tokens): top1=0.61451, top5=0.702755, top10=0.72297

Transformer v2 mid (L=10, d_model=768, n_layer=6, n_head=12, d_ff=2048, grad_accum=4)
Train command:
`uv run python v2/train_inverter_v2.py --idx openwebtext_200m_idx.npy --val openwebtext_200m_val.npy --dataset vietgpt/openwebtext_en --model openai/gpt-oss-20b --seq-len 32 --layers 10 --batch-size 32 --grad-accum 4 --steps 25000 --out inverter_v2_l10_accum.pt --layer-gating --logit-softcap 30 --d-model 768 --n-layer 6 --n-head 12 --d-ff 2048 --adam-lr 3e-4 --muon-lr-factor 4.0 --warmup-ratio 0.01 --warmdown-ratio 0.20 --attn-impl flash --compile --wandb --wandb-project expert-inversion --wandb-run-name inverter-v2-l10-25k-accum`
Eval command:
`uv run python v2/eval_inverter_v2.py --idx openwebtext_200m_idx.npy --val openwebtext_200m_val.npy --dataset vietgpt/openwebtext_en --model openai/gpt-oss-20b --seq-len 32 --layers 10 --max-tokens 200000000 --sample-tokens 200000 --batch-size 8 --topk 1,5,10 --checkpoint inverter_v2_l10_accum.pt --d-model 768 --n-layer 6 --n-head 12 --d-ff 2048 --logit-softcap 30 --layer-gating --attn-impl flash`
Result (200k tokens): top1=0.89641, top5=0.93759, top10=0.94527

Generated text eval (5k tokens, generated-only)
Command:
`uv run python generate_and_eval.py --prompt "Explain the physics of black holes in simple terms." --max-new-tokens 5000 --seq-len 32 --layers 10 --mlp-layers 5 --tx-layers 10 --mlp-ckpt inverter_mlp_l5_50k.pt --tx-ckpt inverter_v2_l10_accum.pt --tx-d-model 768 --tx-n-layer 6 --tx-n-head 12 --tx-d-ff 2048 --layer-gating --attn-impl flash_attention_2 --eval-generated-only --out gen_eval.json`
Result (generated tokens): mlp_top1=0.9994, tx_top1=1.0

Transformer v4 multihot (L=10, d_model=768, n_layer=6, n_head=12, d_ff=2048)
Eval command:
`uv run python v4/eval_inverter_v4.py --idx openwebtext_200m_idx.npy --dataset vietgpt/openwebtext_en --model openai/gpt-oss-20b --seq-len 32 --layers 10 --max-tokens 200000000 --sample-tokens 200000 --batch-size 8 --topk 1,5,10 --checkpoint inverter_v4_l10_multihot.pt --d-model 768 --n-layer 6 --n-head 12 --d-ff 2048 --logit-softcap 30 --layer-gating --attn-impl flash --input-mode multihot`
Result (200,137 tokens): top1=0.8852, top5=0.9369, top10=0.9448

Text eval (text.txt, v2 transformer)
Command:
`uv run python generate_and_eval.py --text-file text.txt --max-new-tokens 0 --seq-len 32 --layers 10 --tx-backend v2 --tx-ckpt inverter_v2_l10_accum.pt --tx-d-model 768 --tx-n-layer 6 --tx-n-head 12 --tx-d-ff 2048 --layer-gating --attn-impl flash_attention_2 --out user_text_eval.json`
Result (2,584 tokens): top1=0.7663, top5=0.8266, top10=0.8402

Text eval (text.txt, v4 multihot)
Command:
`uv run python generate_and_eval.py --text-file text.txt --max-new-tokens 0 --seq-len 32 --layers 10 --tx-backend v4 --tx-input-mode multihot --tx-ckpt inverter_v4_l10_multihot.pt --tx-d-model 768 --tx-n-layer 6 --tx-n-head 12 --tx-d-ff 2048 --layer-gating --attn-impl flash_attention_2 --out user_text_eval_v4.json`
Result (2,584 tokens): top1=0.7604, top5=0.8332, top10=0.8437

Generated eval (1k tokens, v4 multihot)
Command:
`uv run python generate_and_eval.py --prompt "Write a concise overview of black holes, including formation, event horizon, and Hawking radiation." --max-new-tokens 1000 --seq-len 32 --layers 10 --tx-backend v4 --tx-input-mode multihot --tx-ckpt inverter_v4_l10_multihot.pt --tx-d-model 768 --tx-n-layer 6 --tx-n-head 12 --tx-d-ff 2048 --layer-gating --attn-impl flash_attention_2 --eval-generated-only --out gen_eval_v4_1k.json`
Result (1,000 tokens): top1=0.7180, top5=0.9370, top10=0.9990

Generated eval (1k tokens, v2 + MLP)
Command:
`uv run python generate_and_eval.py --prompt "Write a concise overview of black holes, including formation, event horizon, and Hawking radiation." --max-new-tokens 1000 --seq-len 32 --layers 10 --mlp-ckpt inverter_mlp_l5_50k.pt --mlp-layers 5 --tx-backend v2 --tx-ckpt inverter_v2_l10_accum.pt --tx-layers 10 --tx-d-model 768 --tx-n-layer 6 --tx-n-head 12 --tx-d-ff 2048 --layer-gating --attn-impl flash_attention_2 --eval-generated-only --out gen_eval_v2_mlp_1k.json`
Result (1,000 tokens): mlp top1=0.6560, top5=0.7180, top10=0.7180; v2 top1=0.7500, top5=0.7500, top10=0.7500

Transformer v5 multihot (L=24, d_model=768, n_layer=6, n_head=12, d_ff=2048, per-layer MLP)
Eval command:
`uv run python v5/eval_inverter_v5.py --idx openwebtext_200m_idx.npy --dataset vietgpt/openwebtext_en --model openai/gpt-oss-20b --seq-len 32 --layers 24 --sample-tokens 200000 --batch-size 8 --topk 1,5,10 --checkpoint inverter_v5_l10_multihot.pt --d-model 768 --n-layer 6 --n-head 12 --d-ff 2048 --layer-hidden 64 --layer-proj 64 --logit-softcap 30 --layer-gating --attn-impl flash`
Result (200,137 tokens): top1=0.9244, top5=0.9526, top10=0.9571

V5 classic tests (text.txt + sanity + hook + generated)
Text (chunked router):
Result (2,584 tokens): top1=0.8088, top5=0.8522, top10=0.8599
Text shuffle sanity:
Result (2,584 tokens): top1=0.0294, top5=0.0402, top10=0.0472
Text random experts sanity:
Result (2,584 tokens): top1=0.00116, top5=0.00310, top10=0.00426
Text hook-based router:
Result (2,584 tokens): top1=0.8030, top5=0.8529, top10=0.8611
Generated (1,000 tokens):
Result: top1=0.7180, top5=0.9990, top10=1.0


root@a1a0f92ae357:/workspace/lol# uv run python v5/eval_inverter_v5.py \
  --idx openwebtext_200m_idx.npy \
  --dataset vietgpt/openwebtext_en \
  --model openai/gpt-oss-20b \
  --seq-len 32 \
  --layers 24 \
  --max-tokens 200000000 \
  --sample-tokens 10000000 \
  --batch-size 8 \
  --topk 1,5,10 \
  --checkpoint inverter_v5_l10_multihot.pt \
  --d-model 768 --n-layer 6 --n-head 12 --d-ff 2048 \
  --layer-hidden 64 --layer-proj 64 \
  --logit-softcap 30 --layer-gating \
  --attn-impl flash \
  --start-state train_state_v5.json \
  --hard-exit
Starting from --start-state: tokens_seen=100915841 example_index=95588 example_token_offset=1824 step=25000
Resolving data files: 100%|████████████████████████████████████████████████| 20/20 [00:00<00:00, 13929.94it/s]
{
  "tokens": 10000027,
  "accuracy": {
    "1": 0.9119059378539678,
    "5": 0.942529455170471,
    "10": 0.9479804404528108
  },
  "start_state": {
    "tokens_seen": 100915841,
    "example_index": 95588,
    "example_token_offset": 1824,
    "step": 25000
  },
  "skip_tokens_requested": 0
}
root@a1a0f92ae357:/workspace/lol# 

root@a1a0f92ae357:/workspace/lol# uv run python v5/eval_inverter_v5_noise_sweep.py \
  --idx openwebtext_slice2m_ex200000_idx.npy \
  --dataset vietgpt/openwebtext_en \
  --model openai/gpt-oss-20b \
  --seq-len 32 \
  --layers 24 \
  --max-tokens 2000000 \
  --sample-tokens 10000 \
  --batch-size 8 \
  --topk 1,5,10 \
  --checkpoint inverter_v5_l10_multihot.pt \
  --d-model 768 --n-layer 6 --n-head 12 --d-ff 2048 \
  --layer-hidden 64 --layer-proj 64 \
  --logit-softcap 30 --layer-gating \
  --attn-impl flash \
  --start-state slice_start_ex200000.json \
  --seed 0 \
  --hard-exit
Starting from --start-state: tokens_seen=0 example_index=200000 example_token_offset=0 step=0
Resolving data files: 100%|████████████████████████| 20/20 [00:00<00:00, 15911.62it/s]
{
  "tokens": 10000,
  "topk": [
    1,
    5,
    10
  ],
  "seed": 0,
  "noise_rates": [
    0.0,
    0.1,
    0.2,
    0.3,
    0.4,
    0.5,
    0.6,
    0.7,
    0.8,
    0.9
  ],
  "sweep": [
    {
      "noise_rate": 0.0,
      "corrupted_tokens": 0,
      "corrupted_fraction_observed": 0.0,
      "accuracy_noisy": {
        "1": 0.9233,
        "5": 0.9492,
        "10": 0.9546
      },
      "accuracy_clean": {
        "1": 0.9233,
        "5": 0.9492,
        "10": 0.9546
      }
    },
    {
      "noise_rate": 0.1,
      "corrupted_tokens": 970,
      "corrupted_fraction_observed": 0.097,
      "accuracy_noisy": {
        "1": 0.8328,
        "5": 0.8568,
        "10": 0.862
      },
      "accuracy_clean": {
        "1": 0.9233,
        "5": 0.9492,
        "10": 0.9546
      }
    },
    {
      "noise_rate": 0.2,
      "corrupted_tokens": 1989,
      "corrupted_fraction_observed": 0.1989,
      "accuracy_noisy": {
        "1": 0.7386,
        "5": 0.7598,
        "10": 0.7646
      },
      "accuracy_clean": {
        "1": 0.9233,
        "5": 0.9492,
        "10": 0.9546
      }
    },
    {
      "noise_rate": 0.3,
      "corrupted_tokens": 2949,
      "corrupted_fraction_observed": 0.2949,
      "accuracy_noisy": {
        "1": 0.6509,
        "5": 0.669,
        "10": 0.6731
      },
      "accuracy_clean": {
        "1": 0.9233,
        "5": 0.9492,
        "10": 0.9546
      }
    },
    {
      "noise_rate": 0.4,
      "corrupted_tokens": 3915,
      "corrupted_fraction_observed": 0.3915,
      "accuracy_noisy": {
        "1": 0.5634,
        "5": 0.5781,
        "10": 0.5816
      },
      "accuracy_clean": {
        "1": 0.9233,
        "5": 0.9492,
        "10": 0.9546
      }
    },
    {
      "noise_rate": 0.5,
      "corrupted_tokens": 4940,
      "corrupted_fraction_observed": 0.494,
      "accuracy_noisy": {
        "1": 0.4686,
        "5": 0.4809,
        "10": 0.4839
      },
      "accuracy_clean": {
        "1": 0.9233,
        "5": 0.9492,
        "10": 0.9546
      }
    },
    {
      "noise_rate": 0.6,
      "corrupted_tokens": 5971,
      "corrupted_fraction_observed": 0.5971,
      "accuracy_noisy": {
        "1": 0.3745,
        "5": 0.3839,
        "10": 0.386
      },
      "accuracy_clean": {
        "1": 0.9233,
        "5": 0.9492,
        "10": 0.9546
      }
    },
    {
      "noise_rate": 0.7,
      "corrupted_tokens": 6979,
      "corrupted_fraction_observed": 0.6979,
      "accuracy_noisy": {
        "1": 0.2799,
        "5": 0.2866,
        "10": 0.2884
      },
      "accuracy_clean": {
        "1": 0.9233,
        "5": 0.9492,
        "10": 0.9546
      }
    },
    {
      "noise_rate": 0.8,
      "corrupted_tokens": 7975,
      "corrupted_fraction_observed": 0.7975,
      "accuracy_noisy": {
        "1": 0.1886,
        "5": 0.1926,
        "10": 0.1936
      },
      "accuracy_clean": {
        "1": 0.9233,
        "5": 0.9492,
        "10": 0.9546
      }
    },
    {
      "noise_rate": 0.9,
      "corrupted_tokens": 9014,
      "corrupted_fraction_observed": 0.9014,
      "accuracy_noisy": {
        "1": 0.0917,
        "5": 0.0936,
        "10": 0.0939
      },
      "accuracy_clean": {
        "1": 0.9233,
        "5": 0.9492,
        "10": 0.9546
      }
    }
  ],
  "start_state": {
    "tokens_seen": 0,
    "example_index": 200000,
    "example_token_offset": 0,
    "step": 0
  }
}


root@a1a0f92ae357:/workspace/lol# uv run python v5/eval_inverter_v5_expert_noise_sweep.py \
  --idx openwebtext_slice2m_ex200000_idx.npy \
  --dataset vietgpt/openwebtext_en \
  --model openai/gpt-oss-20b \
  --seq-len 32 --layers 24 \
  --max-tokens 2000000 --sample-tokens 20000 \
  --batch-size 8 --topk 1,5,10 \
  --checkpoint inverter_v5_l10_multihot.pt \
  --d-model 768 --n-layer 6 --n-head 12 --d-ff 2048 \
  --layer-hidden 64 --layer-proj 64 \
  --logit-softcap 30 --layer-gating \
  --attn-impl flash \
  --start-state slice_start_ex200000.json \
  --seed 0 \
  --hard-exit
Starting from --start-state: tokens_seen=0 example_index=200000 example_token_offset=0 step=0
Resolving data files: 100%|████████████████████████| 20/20 [00:00<00:00, 12187.43it/s]
{
  "tokens": 20000,
  "total_selections": 1920000,
  "layers": 24,
  "router_topk": 4,
  "num_experts": 32,
  "topk": [
    1,
    5,
    10
  ],
  "seed": 0,
  "noise_rates": [
    0.0,
    0.1,
    0.2,
    0.3,
    0.4,
    0.5,
    0.6,
    0.7,
    0.8,
    0.9
  ],
  "sweep": [
    {
      "noise_rate": 0.0,
      "corrupted_selections": 0,
      "corrupted_fraction_of_selections": 0.0,
      "accuracy": {
        "1": 0.9246,
        "5": 0.95225,
        "10": 0.9577
      }
    },
    {
      "noise_rate": 0.1,
      "corrupted_selections": 192150,
      "corrupted_fraction_of_selections": 0.100078125,
      "accuracy": {
        "1": 0.8495,
        "5": 0.92405,
        "10": 0.9365
      }
    },
    {
      "noise_rate": 0.2,
      "corrupted_selections": 384922,
      "corrupted_fraction_of_selections": 0.20048020833333333,
      "accuracy": {
        "1": 0.7106,
        "5": 0.84445,
        "10": 0.8712
      }
    },
    {
      "noise_rate": 0.3,
      "corrupted_selections": 576725,
      "corrupted_fraction_of_selections": 0.30037760416666665,
      "accuracy": {
        "1": 0.5306,
        "5": 0.70185,
        "10": 0.74955
      }
    },
    {
      "noise_rate": 0.4,
      "corrupted_selections": 768106,
      "corrupted_fraction_of_selections": 0.40005520833333336,
      "accuracy": {
        "1": 0.34935,
        "5": 0.5246,
        "10": 0.58145
      }
    },
    {
      "noise_rate": 0.5,
      "corrupted_selections": 960347,
      "corrupted_fraction_of_selections": 0.5001807291666667,
      "accuracy": {
        "1": 0.2057,
        "5": 0.3411,
        "10": 0.3963
      }
    },
    {
      "noise_rate": 0.6,
      "corrupted_selections": 1152250,
      "corrupted_fraction_of_selections": 0.6001302083333333,
      "accuracy": {
        "1": 0.10425,
        "5": 0.1931,
        "10": 0.2362
      }
    },
    {
      "noise_rate": 0.7,
      "corrupted_selections": 1344639,
      "corrupted_fraction_of_selections": 0.7003328125,
      "accuracy": {
        "1": 0.0444,
        "5": 0.0924,
        "10": 0.12095
      }
    },
    {
      "noise_rate": 0.8,
      "corrupted_selections": 1535823,
      "corrupted_fraction_of_selections": 0.7999078125,
      "accuracy": {
        "1": 0.0152,
        "5": 0.0358,
        "10": 0.05015
      }
    },
    {
      "noise_rate": 0.9,
      "corrupted_selections": 1727960,
      "corrupted_fraction_of_selections": 0.8999791666666667,
      "accuracy": {
        "1": 0.004,
        "5": 0.01035,
        "10": 0.01645
      }
    }
  ],
  "start_state": {
    "tokens_seen": 0,
    "example_index": 200000,
    "example_token_offset": 0,
    "step": 0
  }
}