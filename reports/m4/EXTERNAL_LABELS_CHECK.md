# External ground truth check: github.com/klwalker-sb/burntfields_punjab

Checked 2026-12-01 (repository front page / README, root listing, `data/` listing). Report only;
nothing was downloaded or used.

**Answer: no public ground-truth burn labels.** The repository archives code (MIT licence per
the GitHub sidebar; Zenodo 10.5281/zenodo.11225291) for *Detecting crop burning in India using
satellite data* (Walker et al., arXiv:2209.10148, 2022) and *Money (not) to burn* (Jack et al.,
AER: Insights, 2024).

- Ground truth in that work: 3 206 field-perimeter polygons, visited on the ground and delimited
  with GPS, labelled burned / not burned, mainly for the 2019 season (1 Oct - 10 Dec 2019; a
  2018 Sentinel replication is mentioned), study area about 5 600 km² in Punjab. No district is
  named on the pages read, so overlap with Sangrur is unknown.
- The README says the field polygons are personally identifying information and cannot be
  released: the IRB of IFMR (Chennai) prohibits releasing the spatial location of farmers'
  fields. The public `data/shapefiles/clean_2Tp_example.shp` and
  `data/lon_lat_bbox_600m_example.csv` are structure-only examples whose polygons "were moved to
  protect participants' privacy and do not represent real fields". Researchers are invited to
  contact the authors; no public label deposit is named.
- Even with access, the labels are for 2018 / 2019, not the 2025 season studied here, so they
  could not validate our burnt-area map directly. They could support method transfer
  (training on 2019 imagery) under the original IRB terms.

Consequence for this project: no external label set is available. Our metrics stay agreement
with one labeller's visual interpretation, as stated in `REPORT.md`. Asking the authors for
access is a possible next step. It would need an agreement that respects the IRB restriction,
and it fits this project's no-personal-data rule only if the results stay aggregated.
