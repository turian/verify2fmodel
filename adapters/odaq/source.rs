//! Shared ODAQ dataset source constants and selector.
pub const DEFAULT_HUB_DATASET: &str = "turian/ODAQ-Collection";
pub const DEFAULT_HUB_REVISION: &str = "64f2f2e7f8bc43a788d534a6c95a1372eacccf3b";
pub const EXPLICIT_ZENODO_SOURCE: &str = "zenodo";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceKind {
    Hub,
    Zenodo,
}

pub fn is_valid_revision(revision: &str) -> bool {
    revision.len() == 40
        && revision
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

pub fn select_source(odaq_source: &str) -> Result<SourceKind, ()> {
    if odaq_source == EXPLICIT_ZENODO_SOURCE {
        Ok(SourceKind::Zenodo)
    } else if is_valid_revision(odaq_source) {
        Ok(SourceKind::Hub)
    } else {
        Err(())
    }
}
