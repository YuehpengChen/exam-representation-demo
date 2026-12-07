# Synthetic examination scenario generator

[Open the interactive generator](https://yuehpengchen.github.io/exam-representation-demo/)

Generate a fictional examination profile, choose a body mass index shift and compare the decoded baseline and generated scenario in clinical units. Principal component analysis and a small autoencoder learn from simulated measurements. A ridge regression fitted in standardized latent coordinates defines the BMI direction. The achieved shift is displayed separately from the requested shift.

Everything runs in the browser. New baseline inputs are sampled on demand. No participant data, study coefficients, clinical reference ranges, trained study models, uploads, analytics or external libraries. The synthetic associations are illustrative; they do not predict treatment effects.

