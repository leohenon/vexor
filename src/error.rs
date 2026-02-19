use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VorqError {
    DimensionMismatch { expected: usize, got: usize },
    InsufficientData { need: usize, got: usize },
    IndivisibleDimension { dim: usize, num_subspaces: usize },
    InvalidConfig { reason: &'static str },
}

impl fmt::Display for VorqError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DimensionMismatch { expected, got } => {
                write!(f, "dimension mismatch: expected {expected}, got {got}")
            }
            Self::InsufficientData { need, got } => {
                write!(f, "insufficient data: need {need}, got {got}")
            }
            Self::IndivisibleDimension { dim, num_subspaces } => {
                write!(f, "dimension {dim} not divisible by {num_subspaces}")
            }
            Self::InvalidConfig { reason } => write!(f, "invalid config: {reason}"),
        }
    }
}

impl std::error::Error for VorqError {}

pub type Result<T> = std::result::Result<T, VorqError>;

pub(crate) fn check_dim(expected: usize, got: usize) -> Result<()> {
    if got != expected {
        return Err(VorqError::DimensionMismatch { expected, got });
    }
    Ok(())
}

pub(crate) fn check_data_len(data_len: usize, n: usize, dim: usize) -> Result<()> {
    let expected = n.checked_mul(dim).ok_or(VorqError::DimensionMismatch {
        expected: usize::MAX,
        got: data_len,
    })?;
    if data_len != expected {
        return Err(VorqError::DimensionMismatch {
            expected,
            got: data_len,
        });
    }
    Ok(())
}
