@echo off
title EfficientNet-B2 Font Training — 500 families
echo ============================================
echo   EfficientNet-B2 Font Classifier Training
echo   Dataset: D:\MyFonts_dataset (500 families x 5000)
echo   Model: EfficientNet-B2 (9.2M params)
echo   Target: 95%%+ accuracy
echo ============================================
echo.
cd /d E:\MyFonts\MyFonts\backend
.venv\Scripts\python.exe -m app.services.font_identifier.train --model b2 --epochs 30 --target-acc 95.0 --batch-size 64 --num-workers 2
echo.
echo Training finished.
pause
