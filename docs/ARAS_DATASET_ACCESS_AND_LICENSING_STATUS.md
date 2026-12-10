# ARAS dataset access and licensing status

**Access pages checked: 28 November 2026; written confirmation received: 1 December 2026.** This note records what was visible on the original dataset provider pages at the time of checking. It is not legal advice and does not replace written permission from the data provider.

## Official access route

- ARAS project page: https://www.cmpe.boun.edu.tr/aras/
- Download/request page: https://www.cmpe.boun.edu.tr/aras/download.php
- The project page links to a form-mediated download page. The page displays fields for name, email, and message; it asks users to cite the 2013 ARAS paper and lists a contact for download problems. It does not expose an unconditional direct-file URL in the page content reviewed.
- The original dataset paper is Alemdar et al., “ARAS Human Activity Datasets in Multiple Homes with Multiple Residents,” PervasiveHealth 2013, DOI: https://doi.org/10.4108/icst.pervasivehealth.2013.252120.

## Licence interpretation

The official ARAS project and download pages reviewed on 28 November 2026 did not display an explicit dataset-specific licence or a clear statement authorizing redistribution of the raw daily data files. The OpenMETU catalogue record for the 2013 paper displays a Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International notice for “this work”: https://open.metu.edu.tr/handle/11511/36652. That notice is associated with the deposited publication record and must **not** be assumed to license the separate ARAS sensor-data files.

Consequently:

1. Raw `DAY_*.txt` files are not included in this bundle.
2. Do not re-host or redistribute raw dataset files unless the provider's applicable terms or written permission expressly allow it.
3. Written confirmation received from Hande Alemdar on 1 December 2026 states that there is no objection to publishing aggregate statistical results derived from ARAS or distributing independently developed analysis scripts under the MIT License, subject to the restrictions documented below. This confirmation does not address separate institutional ethics or consent requirements.
4. The fact that another research group can access or use ARAS does not by itself establish a redistribution licence.

## ARAS Dataset Permission and Redistribution Conditions

Written confirmation was received on 1 December 2026 from Hande Alemdar regarding the public distribution of research materials derived from the ARAS dataset.

The confirmation states that there is no objection to:
- Publication of aggregate statistical results derived from ARAS.
- Distribution of independently developed analysis scripts under the MIT License.

The permission is conditional on not redistributing, directly or indirectly:
- The original ARAS dataset.
- Raw recordings.
- Individual sensor traces.
- Event-level records.

The MIT License applies exclusively to independently developed code. It does not apply to the original ARAS dataset, and this repository does not modify the dataset's original licensing conditions.

No original ARAS recordings or event-level records are included in this repository.

The original ARAS publication must be cited in the research article, repository, and Zenodo record.

Original publication:
H. Alemdar et al., "ARAS Human Activity Datasets in Multiple Homes with Multiple Residents,"
7th International Conference on Pervasive Computing Technologies for Healthcare,
2013, pp. 232–235.
https://doi.org/10.4108/ICST.PERVASIVEHEALTH.2013.252120
