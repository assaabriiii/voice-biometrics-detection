cd /content/drive/MyDrive/voice-biometrics-detection
while ! grep -q EVAL_DONE logs/chain_sv3tel_eval.log; do sleep 30; done
python -m vbd.train_cm_fa --model rawnet2 --tag rawnet2_e15_g711_s2 --seed 2 --bs 32 --codecs amr_nb,gsm_fr,g711a --epochs 15 --lr 1e-4 --p_noise 0.5 > logs/train_cm_fa_rawnet2_e15_g711_s2.log 2>&1
echo RN2B_DONE
VBD_CM=combo python -m vbd.latency 200 1 > logs/latency_combo_fft_1thread.log 2>&1
echo LAT_DONE
