cd /content/drive/MyDrive/voice-biometrics-detection
while ! grep -q CHAIN_S6B3_DONE logs/chain_s6b3.log; do sleep 30; done
python -m vbd.train_cm_fa --model lcnn --tag lcnn_e15_g711 --codecs amr_nb,gsm_fr,g711a --epochs 15 --lr 3e-4 --p_noise 0.5 > logs/train_cm_fa_lcnn_e15_g711.log 2>&1 && echo G711_DONE
python -m vbd.fusion lcnn_e15_g711 > logs/fusion_lcnn_e15_g711.log 2>&1 && echo FUSION_G711_DONE
echo CHAIN_S6B4_DONE
