# Two failure cases

**t033 – wrong gold that the automatic check missed.** The generator code reads the MCC table as strings and compares them with the integer MCC 7993. The lookup silently fails and the gold says `Unknown`. All three auditor runs gave the correct description (`Video Amusement Game Supplies`), but the official scorer still counted them as agreeing: for this answer it compares only the first number (the transaction count, 2236) and ignores the other fields.

**t026 – wrong gold that the auditor's disagreement exposed.** The merchant's capture delay is `7` days, which should match rules with `>5`. The generator code requires exact string equality and silently drops those rules.

Lesson: replaying the code and checking that the scorer rejects a wrong string cannot detect either error, and a scorer match between auditor and gold is not proof of correctness (the scorer can be too lenient on multi-field answers).
