# Phase 7 Step 2 Test Suite Location

Canonical automated tests for Phase 7 Step 2 reside in [test_phase7_step2_confirmatory_extraction.py](file:///C:/OpenFarm/OpenFarm/services/api/tests/test_phase7_step2_confirmatory_extraction.py) so `unittest discover -s services/api/tests` discovers every phase test cleanly without duplication.

Run on Python 3.14.5 or 3.11.9:
```powershell
C:\Users\Pavan\AppData\Local\Python\pythoncore-3.14-64\python.exe -m unittest services/api/tests/test_phase7_step2_confirmatory_extraction.py -v
```
