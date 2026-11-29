# Public GitHub repository and Zenodo DOI workflow

This is a preparation guide for the project owners. The candidate repository is not yet public and no DOI has been registered.

## Before connecting the archive service

1. Complete `RELEASE_CHECKLIST.md` and resolve every rights, authorship, data-use, environment and reproducibility item.
2. Create the GitHub repository under the research team's authorized account or organization.
3. Add the final `LICENSE` after it is approved. The current `CITATION.cff` contains the author order, affiliations, ORCIDs and repository URL supplied by the authors; confirm these in Zenodo before publication.
4. Push the reviewed repository and verify that it contains only the approved code and results. Do not commit ARAS daily recordings or detailed event-level exports unless written terms expressly permit it.

## Enable GitHub archiving in Zenodo

1. Sign in to Zenodo using the account authorized to publish this research software.
2. Connect the appropriate GitHub account and authorize the integration.
3. In Zenodo's GitHub integration page, synchronize the repository list and enable the intended public repository.
4. Create a reviewed, versioned GitHub release (for example, `v1.0.0`).
5. Check the Zenodo release-processing status and inspect the generated record, metadata, files and archive status.
6. Record the version-specific DOI and the concept DOI only after Zenodo confirms the record is published and the identifiers resolve.
7. Add the registered DOI to the final citation metadata and manuscript Data/Code Availability statement.

Zenodo's current documentation states that enabled GitHub repositories are archived when new releases are created. The DOI belongs to the archived release and is registered when publication is complete; a draft or reserved DOI is not yet a published record.

## Official documentation

- Enable a GitHub repository: https://help.zenodo.org/docs/github/enable-repository/
- Describe software with `CITATION.cff`: https://help.zenodo.org/docs/github/describe-software/citation-file/
- Describe software with `.zenodo.json`: https://help.zenodo.org/docs/github/describe-software/zenodo-json/
- Archive a GitHub release: https://help.zenodo.org/docs/github/archive-software/github-upload/
- DOI versioning: https://zenodo.org/help/versioning

## Metadata precedence

Zenodo documents that when both `CITATION.cff` and `.zenodo.json` are present, `.zenodo.json` takes precedence for the GitHub release metadata and the CFF is ignored for the Zenodo import. This candidate therefore uses the populated `CITATION.cff` as its single active metadata source. Add `.zenodo.json` only if a Zenodo-specific field is needed and ensure the metadata are consistent. The DOI is intentionally omitted until the record is published.
