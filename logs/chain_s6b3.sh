cd /content/drive/MyDrive/voice-biometrics-detection
while [ ! -f results/reports/s6b_lcnn_e15_summary.csv ]; do sleep 30; done
sleep 20
for h in replay vc tts; do python -m vbd.train_cm_fa --model lcnn --tag lcnn_e10_loao_$h --hold $h --epochs 10 --lr 3e-4 --p_noise 0.5 > logs/train_cm_fa_lcnn_e10_loao_$h.log 2>&1; echo LOAO_$h done; done
echo CHAIN_S6B3_DONE
