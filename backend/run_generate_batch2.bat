@echo off
title Font Dataset Generator — Batch 2 (offset 500)
echo ============================================
echo   Font Dataset Generator — Batch 2
echo   Families: 500 (offset 500)
echo   Images per family: 5000
echo   Output: D:\MyFonts_dataset2
echo ============================================
echo.
cd /d E:\MyFonts\MyFonts\backend
.venv\Scripts\python.exe -m app.services.font_identifier.generate_dataset --num-families 500 --family-offset 500 --samples-per-family 5000 --output-dir D:\MyFonts_dataset2
echo.
echo ============================================
echo   Generation complete!
echo ============================================
pause
