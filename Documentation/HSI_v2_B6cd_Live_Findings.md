# B6cd A — la inversió del cas 7 no és robusta als representants

2026-11-03. Complet i verificat; revisió interna, cap PASS extern. Iban trià enumeració completa i certificats dirigits dels mateixos sis inventaris del cas 7, sense seleccionar representants pel signe.

**132.390/132.390 cohorts compatibles, cap incompatibilitat. La inversió estricta universal és falsa per W i Z.** B24 pot quedar per damunt o per davall de cadascuna de les altres fonts. L'original B24 era el mínim del seu rang físic.

| Font | Grups / parells | Cohorts | Màscares | Residu W mínim / màxim |
|---|---|---:|---:|---|
| B22 | 41 / 49 | 4.950 | 8 | −19/446 / +77/1338 |
| B23 | 47 / 75 | 51.840 | 8 | −79/1338 / +5/1338 |
| B24 | 43 / 61 | 75.600 | 4 | −77/1338 / +37/1338 |

Referència del cas 7 fixa: W=1338, E(S_W)=669; Z=564, E(S_Z)=282. No es recentra en representants. Cap signe original és invariant: positius W B22/B23/B24 = 3696/1152/8640; negatius = 1254/50688/66960; cap zero. Mitjanes de residu W ≈ +0,008201, −0,038515, −0,027055.

Rangs de delta residu W: B24−B22 [−77/669,+47/669], B24−B23 [−41/669,+58/669]. Fraccions positives sobre parelles físiques: 1228/5775 i 1067/1575; no empats. B23−B22 té rang [−26/223,+31/669] i també empats. Les freqüències no són probabilitats de població ni p-valors; les cohorts comparteixen 131 grups diferents.

Testimoni directe, mantenint B22/B23 originals: B24 màscara 56 i índexs de parell `[0,0,0,3,0,4]` té S_W=706, superior a 684/632. Només canvien quatre IDs B24 de Q3/copy2 i Q4/exterior respecte de l'original, S_W=592. Mateixos inventaris, altres grups històrics; cap intervenció sobre la font. Els testimonis d'extrems complets estan en `readout_20261103/extreme_witnesses.json`.

Certificació dels 131 grups: 1.700 consultes exactes, 879.021 caràcters de context, 1.738 P locals comptant dos replays. Verificador dels 185 parells i les 132.390 cohorts; inversió comprovada també amb màxim/mínims de scores. Resum racional i assemblatge de diferències compartits i declarats. 586 proves passen, 189 identitats congelades i 185 predecessores intactes. Una asserció de localització de metadades al test es corregí abans de l'execució; XML inicial conservat. Cap fallada científica.

Sis fases 145,346 s, RSS màxima mostrejada 2.004,8 MiB, un worker, cap sostre/retry/resume. Cap H, P global, intervenció, candidat nou o manuscrit modificat. Ancoratges directes diferents no acrediten independència.

B6cc continua sent correcte sobre els seus testimonis; el cas 7 no defineix un règim invers invariant als representants. B6cb tampoc queda invalidat: era un altre conjunt d'inventaris. No hi ha una regla universal de signe/ordre de B24 ni una llei d'escala demostrada. Es manté oberta la recerca de regularitats condicionades i aproximades.

Recomanació pendent: recapitulació global abans d'altres casos puntuals; definir una comparació de distribucions condicionades pel contingut/context i per les còpies amb ponderació prefixada. No executada. STOP; Next: Iban.

Readout canònic: `../../docs/HSI_v2_B6cd_Inversion_Sensitivity_Readout_20261103.md`. Base `results/hsi_v2/inversion_sensitivity/`; execució `B22_B23_B24_panel7_all_representatives_20261103/`; report `readout_20261103/`.
