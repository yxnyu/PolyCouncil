"""Seed / sample `final_hypotheses.json` generator.

Run as a script (``python update_hypotheses.py``) to write a sample
``final_hypotheses.json`` in the current directory. The content is an example
λ_ex hypothesis set: two main hypotheses (H1, H2), each with eight mechanism
entries (M1–M8). The structure mirrors what the council pipeline expects from
its `final_hypotheses` field, so this file is a useful template for testing
downstream tools or seeding a fresh run with prior context.
"""
import json

h1_mechs: list[dict] = []
h2_mechs: list[dict] = []


def write_file() -> None:
    data = {
        "final_hypotheses": {
            "hypotheses": [
                {
                    "id": "H1",
                    "main_hypothesis": (
                        "Structural-anchor → through-space electronic-coupling modulation → "
                        "continuous λ_ex shift. The flexible alkyl chain (Main-694) and the "
                        "rigid phosphonium end group (Init-424) act jointly as structural "
                        "anchors that physically tune the average donor–acceptor separation. "
                        "End-group density (Init%) directly controls the contact probability of "
                        "donor–acceptor pairs within the effective coupling region, modulating "
                        "the through-space charge-transfer (TSCT) strength and producing a "
                        "systematic shift of the excitation wavelength (λ_ex)."
                    ),
                    "mechanisms": h1_mechs,
                    "related_literature": [
                        "crossref:10.22541/au.175678069.97360779/v1",
                        "crossref:10.1039/d5cp03491d/v2/review1",
                        "crossref:10.1021/acs.jpcc.7b08773.s001",
                    ],
                    "tests": [
                        "Synthesise polymer derivatives with different alkyl side-chain "
                        "lengths and test whether chain flexibility produces a non-monotonic "
                        "λ_ex modulation.",
                        "Perform variable-temperature X-ray diffraction (XRD) to correlate "
                        "alkyl-chain packing distance with emission wavelength.",
                    ],
                    "uncertainties": [
                        "Microscopic alkyl-chain folding conformations are hard to quantify "
                        "directly with standard spectroscopic methods.",
                        "Counter-ion effects across different phosphonium species may introduce "
                        "additional variables.",
                    ],
                    "speculative": False,
                    "title": (
                        "Structural-anchor → through-space electronic-coupling modulation "
                        "→ continuous λ_ex shift hypothesis"
                    ),
                },
                {
                    "id": "H2",
                    "main_hypothesis": (
                        "Conformational heterogeneity + selective excitation (REES-like) "
                        "hypothesis. The polymer is not a homogeneous medium but a static or "
                        "quasi-static ensemble of conformational sub-populations with different "
                        "TSCT coupling strengths. λ_ex shifts arise from a Red-Edge "
                        "Excitation-Shift–like effect: excitation photons of different energies "
                        "selectively excite chromophore clusters whose energy gaps match, while "
                        "alkyl-chain flexibility and end-group local fields determine the width "
                        "of the underlying density-of-states distribution."
                    ),
                    "mechanisms": h2_mechs,
                    "related_literature": [
                        "crossref:10.1016/0022-2313(81)90136-8",
                        "crossref:10.1039/d5cp03491d/v2/review1",
                        "crossref:10.22541/au.175678069.97360779/v1",
                    ],
                    "tests": [
                        "Record a full-range excitation–emission matrix (EEM) and check for "
                        "diagonal features as a signature of inhomogeneous broadening.",
                        "Run low-temperature fluorescence measurements to suppress thermal "
                        "motion and isolate the static-disorder contribution.",
                    ],
                    "uncertainties": [
                        "Whether micro-domain phase separation is large enough to produce "
                        "distinct spectral features still needs morphology characterisation.",
                        "The exact contribution of the heavy-atom effect to ISC is hard to "
                        "quantify without transient spectroscopy.",
                    ],
                    "speculative": True,
                    "title": "Conformational heterogeneity + selective-excitation (REES-like) hypothesis",
                },
            ],
            "success": True,
            "remaining_risks": [],
            "likelihood_ranking": {
                "scores": [
                    {"id": "H1", "score": 0.6, "reason": "", "historical_alignment": 0.0, "historical_boosted_score": 0.6},
                    {"id": "H2", "score": 0.4, "reason": "", "historical_alignment": 0.0, "historical_boosted_score": 0.4},
                ],
                "order": ["H1", "H2"],
            },
            "final_summary": {
                "main_hypothesis": (
                    "Structural-anchor → through-space electronic-coupling modulation → "
                    "continuous λ_ex shift. The flexible alkyl chain (Main-694) and the rigid "
                    "phosphonium end group (Init-424) jointly tune the average donor–acceptor "
                    "separation, while end-group density (Init%) controls the donor–acceptor "
                    "contact probability — together driving a systematic TSCT-mediated shift "
                    "of λ_ex."
                ),
                "mechanisms": h1_mechs,
            },
        }
    }

    with open("final_hypotheses.json", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)


# --- H1 mechanisms (M1–M8) ---

h1_mechs.append({
    "id": "M1",
    "title": "Alkyl chain conformational folding control",
    "text": (
        "Main-694 (Alkyl/Chain) serves as a key flexible structural anchor: thermal motion "
        "and conformational freedom of the chain segments govern the polymer's microscopic "
        "folding. Specific folded conformations of the long alkyl chain set the probability "
        "that donor and acceptor groups come close in space, directly promoting or hindering "
        "the formation of a donor–acceptor coupling region. This conformation-driven "
        "pre-organisation allows charge-transfer complexes to form on a non-conjugated "
        "backbone, with a coupling strength that depends strongly on chain flexibility."
    ),
    "high_qy": (
        "Under high-λ_ex conditions, the alkyl chains tend to adopt compact folded "
        "conformations that markedly shorten the donor–acceptor distance and greatly enhance "
        "the TSCT coupling, producing a red-shifted emission spectrum."
    ),
    "low_qy": (
        "Under low-λ_ex conditions, the alkyl chains tend to be extended or constrained, "
        "physically separating donors from acceptors by larger distances and preventing "
        "effective through-space coupling — the system behaves like monomers or weakly "
        "coupled emitters."
    ),
    "evidence_ids": ["crossref:10.1021/acs.jpcc.7b08773.s001"],
    "speculative": False,
    "historical_context": {"references": [], "bridge": ""},
})

h1_mechs.append({
    "id": "M2",
    "title": "End-group density regulated coupling probability",
    "text": (
        "Init% (Numeric) is the key concentration parameter that directly controls the "
        "average distance between donor–acceptor pairs by adjusting end-group spatial "
        "density. According to [crossref:10.22541/au.175678069.97360779/v1], increasing "
        "end-group density markedly raises the statistical probability of donors and "
        "acceptors making effective van-der-Waals-range contacts, thus increasing the "
        "number and connectivity of chromophore clusters. This density effect directly "
        "expands the TSCT pathway, enabling electrons to delocalise and transfer over a "
        "wider spatial range [crossref:10.1039/d5cp03491d/v2/review1]."
    ),
    "high_qy": (
        "High-λ_ex samples correspond to high end-group density environments where "
        "abundant donor–acceptor pairs promote the formation and growth of multi-centre "
        "chromophore clusters, lowering the excited-state energy and red-shifting the "
        "emission."
    ),
    "low_qy": (
        "Low-λ_ex samples have sparse end-group distributions; the average donor–acceptor "
        "distance is too large to form stable pairs within the effective coupling range, "
        "and the system lacks an effective TSCT pathway."
    ),
    "evidence_ids": ["crossref:10.1016/0022-3093(96)00342-0", "crossref:10.5270/esa-v8cz39p"],
    "speculative": False,
    "historical_context": {"references": [], "bridge": ""},
})

h1_mechs.append({
    "id": "M3",
    "title": "Phosphonium steric anchoring and RIM",
    "text": (
        "Init-424 (P-Ph3 / phosphonium) provides strong steric hindrance via its bulky "
        "phenyl substituents and acts as a rigid anchor that fixes the local conformation "
        "around the emissive centre. This rigidity effectively suppresses non-radiative "
        "vibrational/torsional relaxation of the excited state (Restriction of "
        "Intramolecular Motion, RIM), protecting the environment-sensitive TSCT excited "
        "state from non-radiative quenching channels. The rigid microenvironment also helps "
        "preserve the geometric stability of the donor–acceptor coupling region, ensuring "
        "an efficient radiative transition."
    ),
    "high_qy": (
        "Under high-λ_ex conditions, the phosphonium rigid-anchoring effect is maximised, "
        "locking conformations favourable for strong TSCT coupling, suppressing energy "
        "dissipation, and sustaining long-wavelength emission."
    ),
    "low_qy": (
        "Under low-λ_ex conditions, the emissive centre lacks sufficient spatial locking — "
        "excitons easily dissipate energy through free molecular rotation or vibration, "
        "and efficient TSCT emission becomes hard to sustain."
    ),
    "evidence_ids": ["crossref:10.5270/esa-hhiapxl"],
    "speculative": False,
    "historical_context": {"references": [], "bridge": ""},
})

h1_mechs.append({
    "id": "M4",
    "title": "Sulfur-enhanced polarizability coupling",
    "text": (
        "Main-429 (Alkyl/Chain, sulfur-containing) introduces sulfur atoms with high "
        "polarisability into the polymer backbone. The high polarisability of sulfur "
        "markedly enhances dispersion and induction interactions between donor and "
        "acceptor pairs, physically increasing the through-space charge-transfer (TSCT) "
        "strength. At the same time, the sulfur heavy-atom effect may promote intersystem "
        "crossing (ISC), which can enrich TSCT emission via triplet pathways but may also "
        "introduce extra non-radiative channels (k_nr) that affect the final quantum yield."
    ),
    "high_qy": (
        "High λ_ex correlates with micro-regions rich in thioether segments, where the "
        "high-polarisability environment created by sulfur enables stronger electron-cloud "
        "overlap and TSCT coupling, markedly lowering the emissive state energy."
    ),
    "low_qy": (
        "Low λ_ex correlates with regions lacking sulfur, where the lower environmental "
        "polarisability gives weak through-space electronic coupling and insufficient "
        "donor–acceptor interaction to produce a large spectral red-shift."
    ),
    "evidence_ids": ["crossref:10.1096/rnac2025.s01.p04"],
    "speculative": False,
    "historical_context": {"references": [], "bridge": ""},
})

h1_mechs.append({
    "id": "M5",
    "title": "Carbonyl dipole-stabilized TSCT",
    "text": (
        "The polar ester groups of Main-790 (Ester/Carbonyl) build an oriented-dipole-rich "
        "microenvironment inside the polymer. These oriented dipoles can electrostatically "
        "stabilise nearby polar TSCT excited states and lower their potential-energy "
        "surface [crossref:10.1016/0009-2614(82)83017-0]. Analogous to solvation in a "
        "polar solvent, the local field produced by the carbonyl strongly stabilises "
        "charge-separated species, making electron transfer energetically more favourable "
        "[crossref:10.1016/j.jlumin.2011.09.002]."
    ),
    "high_qy": (
        "Under high-λ_ex conditions, carbonyl dipoles form favourable electrostatic "
        "interactions with polar TSCT excitons; the resulting stabilisation lowers the "
        "excited-state energy and red-shifts the emission."
    ),
    "low_qy": (
        "Under low-λ_ex conditions, the local dipoles are misoriented or too far from the "
        "donor–acceptor pair to provide sufficient electrostatic stabilisation, leaving "
        "the excited-state energy high."
    ),
    "evidence_ids": [
        "crossref:10.1016/0009-2614(82)83017-0",
        "crossref:10.47689/innovations-in-edu-vol-iss1-pp188-189",
    ],
    "speculative": False,
    "historical_context": {"references": [], "bridge": ""},
})

h1_mechs.append({
    "id": "M6",
    "title": "Ionic electrostatic ordering",
    "text": (
        "Init-1525 (Ammonium/Amine) introduces ionic centres whose strong electrostatic "
        "interactions restrict the motion of surrounding chain segments and markedly "
        "increase local microviscosity. This electrostatic-induced rigidification forces "
        "chromophores to orient within a constrained space, favouring ordered molecular "
        "packing. The resulting local order reduces structural defects and promotes "
        "effective orbital overlap between donor and acceptor."
    ),
    "high_qy": (
        "High-λ_ex samples show ion-induced ordered local domains that promote regular "
        "donor–acceptor alignment, greatly enhancing charge-transfer efficiency and "
        "coupling strength."
    ),
    "low_qy": (
        "Low-λ_ex samples show weak or scattered ionic interactions; the chain segments "
        "remain in disordered, relaxed states and cannot form the ordered packing required "
        "for efficient TSCT."
    ),
    "evidence_ids": ["crossref:10.47689/innovations-in-edu-vol-iss1-pp173-174"],
    "speculative": False,
    "historical_context": {"references": [], "bridge": ""},
})

h1_mechs.append({
    "id": "M7",
    "title": "Specific phosphonium geometry matching",
    "text": (
        "Init-68 (P-Ph3 / phosphonium) represents a phosphonium end group with a specific "
        "stereochemistry. Different substituent arrangements directly change the spatial "
        "complementarity between the phosphorus centre and the surrounding donor groups. "
        "Only optimised geometries maximise the donor–acceptor orbital-overlap integral, "
        "which is the key structural prerequisite for an efficient TSCT emissive centre. "
        "Geometric matching determines the kinetic barrier for electron transfer."
    ),
    "high_qy": (
        "High λ_ex corresponds to phosphonium geometries with excellent matching, allowing "
        "the donor electron cloud to penetrate deeply into the acceptor region and produce "
        "the most efficient charge transfer."
    ),
    "low_qy": (
        "Low λ_ex corresponds to spatially mismatched geometries where steric hindrance "
        "blocks electron transfer, leaving only weak coupling or localised emission."
    ),
    "evidence_ids": ["crossref:10.1039/d5cp03491d/v2/review1"],
    "speculative": False,
    "historical_context": {"references": [], "bridge": ""},
})

h1_mechs.append({
    "id": "M8",
    "title": "Local polarity tuning by ester groups",
    "text": (
        "Main-347 (Ester/Carbonyl) provides a chemical handle for tuning the local "
        "dielectric constant. Changing the density and distribution of ester groups along "
        "the polymer chain fine-tunes the average polarity of the polymer matrix. This "
        "shift in the dielectric environment affects the donor–acceptor Coulomb "
        "interaction through dielectric screening. An appropriate dielectric environment "
        "reduces the energetic penalty of charge separation and helps form and stabilise "
        "the through-space charge-transfer (TSCT) state."
    ),
    "high_qy": (
        "Under high-λ_ex conditions, a suitable dielectric background effectively screens "
        "the Coulomb repulsion of separated charges, helping stabilise the low-energy TSCT "
        "state and enabling long-wavelength emission."
    ),
    "low_qy": (
        "Under low-λ_ex conditions, the dielectric environment mismatches the requirements "
        "of the charge-transfer state, leaving charge-separated species unstable and "
        "biasing the system toward higher-energy local excited states."
    ),
    "evidence_ids": ["crossref:10.1007/springerreference_37263"],
    "speculative": False,
    "historical_context": {"references": [], "bridge": ""},
})


# --- H2 mechanisms (M1–M8) ---

h2_mechs.append({
    "id": "M1",
    "title": "Static disorder induced energetic broadening",
    "text": (
        "The random-coil nature of Main-694 (Alkyl/Chain) makes donor–acceptor distances "
        "in the system have a broad static-disorder distribution. This frozen structural "
        "disorder maps directly to inhomogeneous broadening of the electronic levels, so "
        "the system simultaneously hosts strongly and weakly coupled sites. Following the "
        "principle of [crossref:10.1016/0022-2313(81)90136-8], changing the excitation "
        "wavelength is in fact scanning this broad ground-state population distribution."
    ),
    "high_qy": (
        "High-λ_ex observations are attributed to low-energy photons selectively exciting "
        "deep-energy sites in the tight-packing tail of the distribution — these usually "
        "correspond to strongly coupled conformations."
    ),
    "low_qy": (
        "Low-λ_ex observations are attributed to high-energy photons exciting the more "
        "abundant high-energy weakly coupled sites that represent the average conformation "
        "of the ensemble."
    ),
    "evidence_ids": ["crossref:10.1016/0022-2313(81)90136-8"],
    "speculative": True,
    "historical_context": {"references": [], "bridge": ""},
})

h2_mechs.append({
    "id": "M2",
    "title": "Deep trap formation by strong acceptors",
    "text": (
        "Init-424 (P-Ph3 / phosphonium) acts as a strong electron acceptor and creates "
        "very-low-energy localised trap states within the polymer's statistical "
        "distribution. These special sites are the bottom of an exciton energy funnel and "
        "capture excitation energy that migrates to them. Following the TSCT description "
        "in [crossref:10.1039/d5cp03491d/v2/review1], even a small number of very strongly "
        "coupled donor–acceptor pairs can contribute a substantial red-shifted emission "
        "[crossref:10.22541/au.175678069.97360779/v1]."
    ),
    "high_qy": (
        "High λ_ex corresponds to excitation energy reaching the phosphonium-dominated "
        "deep trap states — directly injected or via energy-migration — producing "
        "long-wavelength emission."
    ),
    "low_qy": (
        "Low λ_ex corresponds to excitation of the many shallow traps in the background "
        "matrix, which have not yet relaxed down to the lowest energy levels."
    ),
    "evidence_ids": [
        "crossref:10.22541/au.175678069.97360779/v1",
        "crossref:10.1039/d5cp03491d/v2/review1",
    ],
    "speculative": True,
    "historical_context": {"references": [], "bridge": ""},
})

h2_mechs.append({
    "id": "M3",
    "title": "Concentration-dependent density of states",
    "text": (
        "Increasing Init% (Numeric) does more than shorten the average donor–acceptor "
        "distance — more importantly, it reshapes the density of states (DOS) of "
        "donor–acceptor coupled states. High end-group concentration markedly raises the "
        "statistical probability of forming extremely tight clusters, extending the DOS "
        "tail toward low energies. This broadened DOS provides the thermodynamic room for "
        "a large λ_ex modulation [crossref:10.22541/au.175678069.97360779/v1]."
    ),
    "high_qy": (
        "High-λ_ex observations stem directly from the substantially raised low-energy "
        "tail of the DOS in high-concentration samples, making low-energy excitation much "
        "more effective."
    ),
    "low_qy": (
        "Low-λ_ex observations reflect the narrower DOS of low-concentration samples — "
        "the lack of a low-energy tail means only higher-energy photons can excite the "
        "system."
    ),
    "evidence_ids": ["crossref:10.22541/au.175678069.97360779/v1"],
    "speculative": True,
    "historical_context": {"references": [], "bridge": ""},
})

h2_mechs.append({
    "id": "M4",
    "title": "Local electric field heterogeneity",
    "text": (
        "Random spatial orientation of Main-790 (Ester/Carbonyl) leads to strong spatial "
        "fluctuations of the local electric field inside the polymer. Chromophores in "
        "different electrostatic environments feel different Stark shifts, splitting their "
        "energy levels. This electrostatic-environment heterogeneity is an important "
        "physical origin of inhomogeneous spectral broadening."
    ),
    "high_qy": (
        "High λ_ex correlates with chromophores sitting in strong local fields whose "
        "excited-state energies are markedly lowered by the strong Stark effect."
    ),
    "low_qy": (
        "Low λ_ex correlates with chromophores in weak fields or in regions where local "
        "fields cancel — their energy levels remain higher and less affected by the "
        "environment."
    ),
    "evidence_ids": ["crossref:10.1016/0009-2614(82)83017-0"],
    "speculative": True,
    "historical_context": {"references": [], "bridge": ""},
})

h2_mechs.append({
    "id": "M5",
    "title": "Heavy atom induced intersystem crossing",
    "text": (
        "Beyond the polarisability effect on energy levels, sulfur atoms in Main-429 "
        "(Alkyl/Chain, sulfur-containing) may also enhance intersystem-crossing (ISC) "
        "rates via the heavy-atom effect [crossref:10.1039/d5cp03491d/v2/review1]. This "
        "could introduce long-lived triplet-state phosphorescence components into the "
        "emission spectrum. Because triplet levels typically lie below singlet levels, "
        "the triplet contribution manifests as a spectral red-shift "
        "[crossref:10.1016/j.jlumin.2011.09.002]."
    ),
    "high_qy": (
        "High-λ_ex emission may contain a room-temperature phosphorescence contribution "
        "driven by sulfur-promoted spin flipping, allowing the lower-energy triplet state "
        "to participate in emission."
    ),
    "low_qy": (
        "Low-λ_ex emission is dominated by fast singlet fluorescence and lacks a triplet "
        "contribution, so the spectrum is comparatively blue-shifted."
    ),
    "evidence_ids": ["crossref:10.1016/j.jlumin.2011.09.002"],
    "speculative": True,
    "historical_context": {"references": [], "bridge": ""},
})

h2_mechs.append({
    "id": "M6",
    "title": "Steric shielding and site isolation",
    "text": (
        "The large steric bulk of Init-584 (P-Ph3 / phosphonium) may completely isolate "
        "some chromophores in space. These isolated sites cannot participate in long-range "
        "energy migration or aggregate formation and can only show their intrinsic "
        "molecular emission. This site-isolation effect is the main source of the "
        "high-energy (short-wavelength) component of the spectrum "
        "[crossref:10.5270/esa-mv4k6xv]."
    ),
    "high_qy": (
        "High-λ_ex excitation bypasses these isolated sites; the emission comes mainly "
        "from aggregate regions capable of forming effective coupling."
    ),
    "low_qy": (
        "Low λ_ex prominently reveals the single-molecule behaviour of sites isolated by "
        "the bulky groups, manifesting as short-wavelength intrinsic emission."
    ),
    "evidence_ids": ["crossref:10.5270/esa-mv4k6xv"],
    "speculative": True,
    "historical_context": {"references": [], "bridge": ""},
})

h2_mechs.append({
    "id": "M7",
    "title": "Ionic clustering induced micro-domains",
    "text": (
        "Init-1525 (Ammonium/Amine) has a strong tendency to form ion-rich micro-domains "
        "(ionic multiplets). This phase-separation tendency creates two microscopic "
        "regions with very different properties: ion-rich and ion-poor domains. The "
        "emission properties depend on which region predominantly absorbs the excitation "
        "light. Ion-rich domains usually have higher polarity and rigidity."
    ),
    "high_qy": (
        "High λ_ex corresponds to emission from inside ion-rich domains, whose high "
        "polarity and rigidity favour low-energy charge-transfer emission."
    ),
    "low_qy": (
        "Low λ_ex corresponds to emission from the ion-poor matrix, whose environment is "
        "closer to the non-polar bulk polymer and gives shorter-wavelength emission."
    ),
    "evidence_ids": ["crossref:10.1016/j.jlumin.2011.09.002"],
    "speculative": True,
    "historical_context": {"references": [], "bridge": ""},
})

h2_mechs.append({
    "id": "M8",
    "title": "Conformational locking of diverse isomers",
    "text": (
        "Polymer backbones containing Main-592 (Ester/Carbonyl) can have multiple "
        "rotational isomers. In the glassy state these isomers are frozen into specific "
        "conformations and cannot freely interconvert. Each isomer corresponds to a "
        "specific TSCT energy level, so changing the excitation wavelength effectively "
        "scans this frozen-isomer distribution."
    ),
    "high_qy": (
        "High λ_ex excites and detects specific lower-energy planarised or folded "
        "isomers — conformations that favour charge delocalisation."
    ),
    "low_qy": (
        "Low λ_ex excites the population of twisted or extended isomers; these "
        "conformations correspond to higher energy levels and show as short-wavelength "
        "emission."
    ),
    "evidence_ids": ["crossref:10.1021/acs.jpcc.7b08773.s001"],
    "speculative": True,
    "historical_context": {"references": [], "bridge": ""},
})


if __name__ == "__main__":
    write_file()
