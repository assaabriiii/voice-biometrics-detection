cd /content/drive/MyDrive/voice-biometrics-detection
while ! grep -q TRAIN_DONE logs/chain_sv3tel.log; do sleep 30; done
python -m vbd.sv_rescore stage2v3tel > logs/sv_rescore_stage2v3tel.log 2>&1
python -m vbd.fusion lcnn_e15_g711 stage2v3tel > logs/fusion_lcnn_e15_g711__stage2v3tel.log 2>&1
python -m vbd.fusion combo_lcnn_rawnet2 stage2v3tel > logs/fusion_combo_lcnn_rawnet2__stage2v3tel.log 2>&1
echo EVAL_DONE
