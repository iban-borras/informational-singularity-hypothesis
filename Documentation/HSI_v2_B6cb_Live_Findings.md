# B6cb A — signe robust als representants, inventaris encara fixats

2026-11-02. Contrast complet i verificat, revisió interna sense PASS extern. Iban trià enumeració exhaustiva i certificats dirigits dels representants dels mateixos sis inventaris B6bz; cap selecció pel signe.

| Font | Grups certificats | Parells | Cohorts compatibles | Assignacions diferents | Residu W mínim / màxim |
|---|---:|---:|---:|---:|---|
| B22 | 40 | 52 | 12.096 | 2 | −45/428 / −19/428 |
| B23 | 31 | 24 | 2.100 | 2 | −21/428 / −9/428 |
| B24 | 33 | 39 | 28.800 | 1 | +69/428 / +69/428 |

Les 42.996 combinacions previstes són compatibles globalment, amb dotze pares d'aturada disjunts cadascuna. L'original B6ca apareix una vegada per font. El signe és negatiu en totes les cohorts B22/B23 i positiu en totes les B24. La referència uniforme de 64 assignacions queda intacta: E(S_W)=298, total W=428. No es recentra en les freqüències físiques del banc.

B22 realitza les màscares 4/36 en 8.640/3.456 cohorts; B23 les 1/3 en 1.400/700; B24 només la 55. En B22 varia únicament Q4/exterior; en B23, Q2/copy1. Les cohorts comparteixen molts grups i les combinacions no són rèpliques independents. Les mitjanes ponderades del residu W són −263/2996, −17/428 i +69/428. Z concorda en signe, sense ser replicació independent.

Tota cohort B24 supera qualsevol B22 o B23 d'aquest domini. L'ordre B22/B23 varia: delta S_W possible −2, +10, +24 o +36; 17/21 de parelles combinatòries són positives i 4/21 negatives. Aquestes fraccions són descriptives del producte finit, no p-valors ni un model d'independència històrica.

Certificats dels 104 grups: 1.424 consultes exactes d'interval, 128.842 caràcters de context, 1.168 P locals comptant dos replays. No H, P global, intervencions o candidats nous. Ancoratges directes diferents no proven absència de repetició interna ni independència. El verificador comprova els 115 parells i les 42.996 cohorts amb nuclis de cerca/compatibilitat separats; comparteix el resum racional i l'assemblatge de diferències, declarat explícitament.

539 tests en 46 fitxers passen; es conserva l'error inicial d'importació de fixtures, corregit abans d'executar. 181 identitats congelades, 177 predecessores intactes. Sis fases: 83,750 s en total, RSS màxima mostrejada 2.004,1 MiB, un worker, cap sostre o retry. Els límits per fase continuen en 900 s / 4 GiB / 128 MiB.

Conclusió: dins del banc, la separació B24 no depén del representant particular dels sis inventaris. No acredita una tendència de tota la font, una llei d'escala ni una explicació causal dels residus de les cohorts anteriors. La diversitat efectiva d'assignacions és només 2/2/1; ampliar representants no equival a ampliar inventaris.

Recomanació pendent: sensibilitat a altres inventaris comuns amb regla prefixada, publicant tota la cobertura i els casos no informatius. Cap etapa posterior executada. STOP; Next: Iban.

Readout canònic: `../../docs/HSI_v2_B6cb_Representative_Sensitivity_Readout_20261102.md`. Base: `results/hsi_v2/representative_sensitivity/`; execució `B22_B23_B24_all_representatives_20261102/`; notes, figura, manifest i paquet additiu en `readout_20261102/`.
