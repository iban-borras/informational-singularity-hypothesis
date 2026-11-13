# B6db — pic dels centres reproduït, signes dels veïns sensibles al banc

2026-11-04. Complet i verificat; revisió interna sota dispensa, sense PASS extern.

**El pic dels centres es reprodueix; el patró de signes dels originals no.** En el banc `new`, les mitjanes compatibles són **55,4770% → 61,5876% → 58,1933%** i les medianes **55,5350% → 62,1964% → 57,6016%**: totes dues tenen pic estricte en B23, igual que al banc `old`.

La posició alta de l'original B23 també persisteix: percentil empíric **95,8333%** en `new`, davant del **93,8224%** en `old`. Però B22 passa d'una posició molt baixa al **53,7713%**, prop del centre; B24 passa del **27,4752% al 71,7949%**. Les desviacions original−mitjana canvien de **−21,6218 / +14,4221 / −5,9471 pp** a **+1,0840 / +17,1505 / +4,0489 pp**. Els signes són negativa/positiva/negativa en old i positiva/positiva/positiva en new, tant amb mitjanes com amb medianes.

Això conserva dos trets descriptius en els dos bancs examinats —pic dels centres i B23 original alt respecte de la seua referència—, però descarta presentar els dèficits de B22/B24 com una pauta reproduïda ací. El petit excedent mitjà de B22 new no s'interpreta com una separació estadística: el seu original ocupa una posició central de la mostra. Els centres són estimacions empíriques; els signes mesurats no certifiquen els de tota la població compatible.

| Banc | Iteració | Suport complet | Original S | Mitjana | Mediana | Percentil original |
|---|---|---|---|---|---|---|
| old | B22 | 745/8192 (9,0942%) | 31,0952% | 52,7170% | 52,6667% | 3,4899% |
| old | B23 | 259/8192 (3,1616%) | 77,5000% | 63,0779% | 63,1414% | 93,8224% |
| old | B24 | 404/8192 (4,9316%) | 48,5600% | 54,5071% | 54,7612% | 27,4752% |
| new | B22 | 411/8192 (5,0171%) | 56,5610% | 55,4770% | 55,5350% | 53,7713% |
| new | B23 | 384/8192 (4,6875%) | 78,7381% | 61,5876% | 62,1964% | 95,8333% |
| new | B24 | 273/8192 (3,3325%) | 62,2422% | 58,1933% | 57,6016% | 71,7949% |

Tres lots nous fixats de 8.192 intents, llavors 202611040622/23/24. Vint inventaris comuns, marges propis, totes les repeticions i pèrdues de suport conservades; motors B6cy/B6da intactes. Old reutilitzat sense rerun. Cap quota, guia, deduplicació, agrupació de bancs o probabilitat conjunta.

New: suport complet **411/384/273** sobre 8.192 cadascun; pèrdues **7.781/7.808/7.919**. Menors/empats/majors **221/0/190, 368/0/16, 196/0/77**. Tots els intents guardats, S no definit si falta qualsevol inventari.

**983.040 bins nous físicament verificats**, cap certificat pendent. Perfils recomputats des dels bins, comparació de bancs verificada separadament. **94 tests**, 264 identitats amb 261 predecessores intactes. **769,344 s / 145,76 MiB**, 15 fitxers / 13,103,822 bytes. Límits globals 900 s/4 GiB/128 MiB respectats. Fonts/còpies compartides, marges diferents: referències descriptives, cap atribució causal pura, equivalència o p-valor.

**Recomane descompondre el pic dels centres en les vint contribucions d'inventari, en tots dos bancs, amb els recomptes ja guardats.** La pregunta concreta és si els mateixos inventaris sostenen els dos flancs del pic o si una forma agregada semblant amaga compensacions diferents. Per a cada inventari podem comparar la seua proporció mitjana sobre els casos de suport complet i les diferències B23−B22 i B24−B23; la suma dividida per vint ha de recuperar exactament el perfil mitjà global. També podem separar la desviació de cada original respecte d'aquesta referència.

Seria una descomposició descriptiva retrospectiva, prefixant tots els inventaris i els dos flancs, sense triar segons el signe ni generar nous intents. No atribuiria causalment el pic a marges, context o filtre de suport: això exigiria un contrast addicional. Primer cal saber quines contribucions es reprodueixen i quines es compensen.

**Proposta pendent, no executada.** B6ac obert, manuscrit intacte; cap etapa posterior automàtica. STOP al readout. Next: Iban.

[Readout científic](../../docs/HSI_v2_B6db_Undirected_Bank_Replication_Readout_20261104.md) · [Paquet](../results/hsi_v2/undirected_bank_replication/readout_20261104/package_index.json) · [Gràfica](../results/hsi_v2/undirected_bank_replication/readout_20261104/bank_centers_and_deviations.png)
