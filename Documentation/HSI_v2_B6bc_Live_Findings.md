# B6bc — fixed-window intensity pilot: verified live findings

2026-11-01. Complete; internal review under Iban's Grace waiver, no external PASS. Canonical record: `../../docs/HSI_v2_B6bc_Profile_Intensity_Readout_20261101.md`.

One fixed central 1 MiB crop of B6ba factual F3, coordinates [10625844489,10626893065), treated as its own word. Nine controls: nested nominal 0.1/1/5% moved mass, actual 1490/10754/52816 characters (0.142097/1.025581/5.036926%). Six/50/240 disjoint rank1/rank2 groups moved in three fixed cycles each; all ten words distinct. Initial counts, immediate-leaf multiset and P1 counts exactly matched.

Generic protected-inventory theorem and verified endpoint bijections: finite group count T=6956 unchanged; only strict finite ancestors A=18/102/301 can change rank. TV<=M/T<=A/T. At the largest dose, 95.6728% of group identities are protected by construction. Actual M=30/27/18; D/2=19/16/15; global TV=0.273145/0.230017/0.215641%; within-ancestor response=6.31229/5.31561/4.98339%. At the middle dose M=12/13/18 and D/2=5/6/8. Smallest dose M=D=0; all profiles identical despite distinct words. Cancellation means aggregate change can undercount changed identities.

All ten maximum ranks are10, fixed-point probes11; this cropped pilot does not test full F3's rank32 tail. All L/W/Z totals and terminal counts equal; this does not certify terminal word equality. Six nonzero controls increase rank2 counts while reducing some higher ranks. Global distance grows with dose here; ancestor-normalized response does not grow consistently. Within affected rows, individual W/Z/AND values also remain unchanged (posthoc descriptive check of saved data).

52 tests pass after fixing Windows-overlong pytest IDs; initial XML retained.20 Graph/Rope cases,220 P calls,32.234s,125.8MiB sampled peak,one worker,11.16MB producer outputs. Independent literal replay and interval checker:3953 checks,2.109s. All992 prior package entries unchanged. No H/new B, full F3 intervention, universal/fractal inference, manuscript edit or B6ac closure.

Read `results/hsi_v2/profile_intensity/readout_20261101/analysis.json`, `verification.json`, `readout_notes.json`, then the producer `comparison.json`, `planning.json`, `admission.json`, per-control `_certificate.json` and all profiles. Delivery index extends the complete B6bb index. Frozen producer/checker/contracts remain immutable; routing/log/mailbox are not package members.

Next proposed scientific question: does weak ancestor response survive interventions aimed at rank-determining branches, compared with non-determining branches and generic structures? Not executed or authorized as a new experiment. Current pilot stops here. Next: Iban.
