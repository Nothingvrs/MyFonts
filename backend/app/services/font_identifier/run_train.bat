@echo off
title EfficientNet-B0 Font Training
echo ============================================
echo   Font Classifier Training
echo   Dataset: D:\MyFonts_dataset (20 families)
echo   Model: EfficientNet-B0
echo   Target: 99%% accuracy
echo ============================================
echo.
cd /d E:\MyFonts\MyFonts\backend
.venv\Scripts\python.exe -m app.services.font_identifier.train --resume --epochs 100 --target-acc 99.0 --batch-size 32 --num-workers 2
echo.
echo Training complete!
pause
