cd /content/drive/MyDrive/voice-biometrics-detection
python -m vbd.bootstrap > logs/bootstrap_sv3tel.log 2>&1
python -m vbd.codec_cache pool amr_nb >> logs/bootstrap_sv3tel.log 2>&1
python -m vbd.codec_cache pool gsm_fr >> logs/bootstrap_sv3tel.log 2>&1
echo PREP_DONE
python -m vbd.train_sv --name stage2v3tel --init checkpoints/sv/stage2v2/best.pt --epochs 8 --iters 400 --bs 64 --lr 2e-5 \
  --exclude data/protocols/pool_exclude_dup_suspects.csv --codecs amr_nb,gsm_fr --p_codec 0.6 --p_mulaw 0.2 --resume >> logs/train_sv_stage2v3tel.log 2>&1
echo TRAIN_DONE
