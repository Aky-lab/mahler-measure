# An Effective One-Third Bound for Mahler Measure from Two Logarithmic Kernels

[Read the paper](paper.pdf) · [Immutable release](https://github.com/Aky-lab/mahler-measure/releases/tag/v1.0) · [Publication catalogue](https://aky-lab.github.io/publications/)

Every algebraic number of degree $d\ge3$ that is not a root of unity satisfies
$$
 \log M(\alpha)\ge 0.336592112734
 \left(\frac{\log\log d}{\log d}\right)^3 .
$$
We use the Gram inequality for a difference of two logarithmic kernels, together with prime resultants. A finite interval calculation covers the intermediate degrees and explicit prime estimates control the entire tail. The same inequality recovers Louboutin's asymptotic constant $9/4$. We prove that arbitrary nonnegative prime weights and summable nonnegative Fourier coefficients cannot improve that constant in this inequality.

## Verification

Run the following commands in an isolated Python 3.12 environment. Leave assertions enabled.

~~~sh
python -m pip install -r requirements.txt
python verify.py
tectonic main.tex
~~~

The supplied PDF is the reviewed build. The build command generates a new main.pdf. See [check.log](check.log) for the numerical or algebraic checks performed. These checks cover specified calculations. The general proofs are written arguments.

## Credit and license

[Akram Younso](https://orcid.org/0009-0006-1344-0197) directed the project and is the contact. AI systems developed the mathematical arguments, prepared the text and assisted with verification. The manuscript and TeX source are licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

## Research support

I welcome support from AI research laboratories, particularly computing time and access to advanced AI models for further research and formal verification. [Contact Akram Younso](mailto:AkramYounso@protonmail.com).
