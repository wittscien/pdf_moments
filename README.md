2026.12.9

This is my project folder studying the PDF moments from the gradient flow. Today the data folder has been updated, together with their format. The reference of this work is "Moments of parton distribution functions of the pion from lattice QCD using gradient flow" and "Probing higher moments of pion parton distribution functions".

The current plan is:
1. There is a typo of the first reference paper, for n = 6. Codex said there is a term missing. Fix it.
2. Modify the current analysis code so that it reads the new data and it should be consistent with the old plots.
3. Perform the analysis with the new data.
4. In note, the thing should be under aux/, and after compilation, the pdf should be copied outside, like other projects. You can write a script to do that. When writting note, the figures the note cite should be under aux/figures, i.e. not from code/figures/ but copied to its own place. Update the new results into the note.
5. During analysis, we should refer to ../flowed_moments_NNLO for the matching coefficients.
6. After this, we should realize that the fitting to the 3pt at present is just a constant fit, and is not enough. We should derive a better form, together with excited states, and the effects from ../references/flowed_operators.pdf. First write to note, then implement.
