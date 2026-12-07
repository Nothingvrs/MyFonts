@echo off
title Font Dataset Generator
echo ============================================
echo   Font Dataset Generator
echo   Families: 500
echo   Images per family: 5000
echo   Output: D:\MyFonts_dataset
echo ============================================
echo.
cd /d E:\MyFonts\MyFonts\backend
.venv\Scripts\python.exe -m app.services.font_identifier.generate_dataset --num-families 500 --samples-per-family 5000
echo.
echo ============================================
echo   Generation complete!
echo ============================================
pause
