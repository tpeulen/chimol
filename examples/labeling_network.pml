# A complete labelling network on T4 lysozyme (148l): five dye positions,
# every pair measured. Run with chimol's `@` -- the script runs the commands
# one per line:
#
#     chimol> @examples/labeling_network.pml
#
# The one command that matters is the `load` of the .fps.json. It is not a
# structure but a *measurement plan*, and loading it does the whole workflow:
# the structure named inside the document is loaded (the document's
# `pdb_path`, resolved beside the document -- see the `Positions` fields),
# every position's accessible volume is computed and added as its own object,
# and the document's ten distances are drawn between the AV mean positions.
# Inside ChiSurf the plan is also handed to the FPS JSON Editor, opened
# populated.
#
# The five sites are on the solvent-exposed surface of lysozyme: residues 3,
# 44, 90, 119 and 144 of chain E, each labelled at its CB. The dyes are the
# shipped presets -- one Alexa488 donor and four acceptors -- and every pair
# (all ten) is declared, so the network is complete: any two dyes form a FRET
# pair whose distance is in the document.
load labeling_network.fps.json

# The rest is presentation.
as cartoon
color grey80, polymer
orient
zoom
