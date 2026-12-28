cd /content/drive/MyDrive/voice-biometrics-detection
while ! grep -q SPOOF_GEN_DONE logs/spoof_gen.log; do sleep 30; done
python -m vbd.bootstrap > logs/bootstrap_s6b.log 2>&1
python -m vbd.eval_spoof vc_knn > logs/eval_spoof_vc_knn.log 2>&1
python -m vbd.eval_spoof tts_mms_knn > logs/eval_spoof_tts_mms_knn.log 2>&1
python -m vbd.train_cm_fa --model lcnn --tag lcnn_all > logs/train_cm_fa_lcnn_all.log 2>&1 && echo LCNN_ALL_DONE
for h in replay vc tts; do python -m vbd.train_cm_fa --model lcnn --tag lcnn_loao_$h --hold $h > logs/train_cm_fa_lcnn_loao_$h.log 2>&1; done; echo LOAO_DONE
python -m vbd.train_cm_fa --model rawnet2 --tag rawnet2_all --bs 32 > logs/train_cm_fa_rawnet2_all.log 2>&1 && echo RAWNET2_ALL_DONE
echo CHAIN_S6B_DONE
