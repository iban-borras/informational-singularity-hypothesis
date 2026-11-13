# B6cc A — la separació de B24 no és invariant en altres inventaris

2026-11-03. Executat i verificat; revisió interna, cap PASS extern. Iban trià huit cohorts globals prefixades amb inventaris per posició de catàleg i representants per coordenades, sense seleccionar pel signe.

**8/8 panells compatibles i avaluables, cap substitució. B24 supera les dues altres fonts en 3/8 (3,4,6); el patró B22/B23 negatius i B24 positiu apareix en 0/8.** Cada panell té la seua pròpia referència de 64 assignacions, idèntica entre profunditats dins del panell. No es reutilitza el centre del pilot.

| Panell | Residu W B22 | Residu W B23 | Residu W B24 |
|---|---:|---:|---:|
| 1 | −0,038259 | +0,149077 | −0,017150 |
| 2 | −0,232739 | −0,239421 | −0,232739 |
| 3 | −0,201754 | −0,166667 | −0,019737 |
| 4 | +0,059048 | −0,022857 | +0,142857 |
| 5 | −0,057319 | +0,073192 | +0,023810 |
| 6 | −0,189904 | +0,122596 | +0,129006 |
| 7 | +0,011211 | −0,027653 | −0,057549 |
| 8 | −0,028962 | +0,014754 | −0,027869 |

B24−B22: 6 positius, 1 empat, 1 negatiu; B24−B23: 4 positius i 4 negatius; B23−B22: 5 positius i 3 negatius. Són recomptes descriptius de panells deterministes i dependents, no probabilitats de població ni p-valors. Z concorda en signe i ordre, sense ser rèplica independent.

El panell 7 és inversió estricta: delta S_W de B24 respecte de B22/B23 = −92/−40. El panell 3 conserva l'ordre amb totes tres fonts negatives; per tant ordre i signe són criteris diferents. En el panell 2 B22/B24 empaten en tota l'assignació canònica, màscara 20.

48 firmes de bloc noves entre 1.741 disponibles; 144 parells seleccionats, 288 places i 232 grups diferents (76/76/80). 15/14/13 IDs s'usen en diversos panells. Ancoratges diferents no proven independència. La selecció lexicogràfica no és aleatòria ni uniforme en pesos/contextos. Els altres sis blocs continuen buits.

Certificació dels 232 grups: 3.250 consultes, 1.753.008 caràcters de context, 3.008 P locals comptant dos replays. Verificador: 144 seleccions, 1.536 permutacions físiques i etiquetes canòniques, 48 productes polinòmics, 2.244 coeficients. Extracció, presentació racional i assemblatge de balances/resum compartits i declarats. 560 proves passen, 185 identitats congelades, 181 predecessores intactes; cap fallada. Sis fases 105,422 s, RSS màxima mostrejada 2.007,3 MiB, un worker, cap sostre/retry. Cap H, P global, intervenció, candidat nou o canvi de manuscrit.

B6cb continua sent vàlid per als seus sis inventaris. B6cc refuta traslladar-ne la separació a tots aquests altres casos, però canvia conjuntament inventaris i testimonis: no atribueix causalment tot el canvi a un sol factor. La robustesa als altres representants dels nous inventaris continua oberta. No es demostra una llei d'escala ni absència d'ordre emergent.

Recomanació pendent: viabilitat de la sensibilitat als representants del panell 7 per distingir inversió robusta de fragilitat dels testimonis. Selecció retrospectiva pel contraexemple observat, mai validació cega. No executat. STOP; Next: Iban.

Readout canònic: `../../docs/HSI_v2_B6cc_Inventory_Sensitivity_Readout_20261103.md`. Base: `results/hsi_v2/inventory_sensitivity/`; execució `B22_B23_B24_eight_inventories_20261103/`; report `readout_20261103/`.
