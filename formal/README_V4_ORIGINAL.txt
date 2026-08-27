Files:
- qauth5g_security_full_v4.pv
- run_proverif_full_v4_save_desktop.py

How to run:
1) Put both files in the same folder, for example Downloads.
2) Open terminal in that folder.
3) Run:
   python3 run_proverif_full_v4_save_desktop.py

What happens:
- ProVerif runs on qauth5g_security_full_v4.pv
- The full stdout/stderr is saved automatically to:
  ~/Desktop/qauth5g_proverif_output_YYYYMMDD_HHMMSS.txt

Direct terminal alternative:
proverif qauth5g_security_full_v4.pv > ~/Desktop/qauth5g_output.txt 2>&1

Purpose of v4:
- fixes V2I by requiring a signed bootstrap message
- fixes Phase 4 by requiring a credential-bound reporter signature
- keeps the stronger Phase 3 binding from v3
