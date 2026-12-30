; FRET labelling pairs on T4 lysozyme (148L, chain E), drawn Calpha to Calpha.
;   load chimol/data/demos/148l.pdb
;   pbond_load examples/pseudobonds/t4l_fret_pairs.pb
;   pbond_load examples/pseudobonds/t4l_crosslinks.csv
;   pbond_color satisfied, 30, t4l_crosslinks
;   pbond_list
;
; Two atom specifications per line and an optional colour. A specification
; is PyMOL's macro (chain/residue/atom) or ChimeraX's /chain:residue@atom.
; radius = 0.35
; dashes = 7
E/8/CA      E/69/CA     orange
E/44/CA     E/150/CA    orange
/E:69@CA    /E:132@CA   cyan
/E:86@CA    /E:132@CA   0.4,0.9,0.4
