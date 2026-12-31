//! Human-readable reformulation summaries and model-aware details.

use std::fmt;

use super::{IndicatorReformulationArtifacts, SosReformulationArtifacts};
use crate::display::write_line;
use crate::{ConstraintId, ModelCore};

/// Displays a reformulation's generated variables and rows using model names.
#[derive(Debug)]
pub struct ReformulationDisplay<'a> {
    model: &'a ModelCore,
    report: Report<'a>,
}

#[derive(Debug)]
enum Report<'a> {
    Sos(&'a SosReformulationArtifacts),
    Indicator(&'a IndicatorReformulationArtifacts),
    #[cfg(feature = "gdp")]
    Gdp(&'a crate::gdp::GdpReformulationReport),
}

impl<'a> ReformulationDisplay<'a> {
    pub(crate) const fn sos(report: &'a SosReformulationArtifacts, model: &'a ModelCore) -> Self {
        Self { model, report: Report::Sos(report) }
    }

    pub(crate) const fn indicator(
        report: &'a IndicatorReformulationArtifacts,
        model: &'a ModelCore,
    ) -> Self {
        Self { model, report: Report::Indicator(report) }
    }

    #[cfg(feature = "gdp")]
    pub(crate) const fn gdp(
        report: &'a crate::gdp::GdpReformulationReport,
        model: &'a ModelCore,
    ) -> Self {
        Self { model, report: Report::Gdp(report) }
    }
}

impl fmt::Display for SosReformulationArtifacts {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "SOS reformulation #{}: {} generated variable{}, {} generated constraint{}",
            self.source.index(),
            self.variables.len(),
            plural(self.variables.len()),
            self.constraints.len(),
            plural(self.constraints.len())
        )
    }
}

impl fmt::Display for IndicatorReformulationArtifacts {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Indicator reformulation #{}: {} generated constraint{}",
            self.source.index(),
            self.constraints.len(),
            plural(self.constraints.len())
        )
    }
}

#[cfg(feature = "gdp")]
impl fmt::Display for crate::gdp::GdpReformulationReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "GDP reformulation: {} generated variable{}, {} generated constraint{}, {} Hull {}",
            self.generated_variables.len(),
            plural(self.generated_variables.len()),
            self.generated_rows.len(),
            plural(self.generated_rows.len()),
            self.hull_variables.len(),
            if self.hull_variables.len() == 1 { "copy" } else { "copies" }
        )?;
        if !self.generated_soc_constraints.is_empty() {
            write!(
                f,
                ", {} generated cone{}",
                self.generated_soc_constraints.len(),
                plural(self.generated_soc_constraints.len())
            )?;
        }
        if !self.hull_epigraphs.is_empty() {
            write!(
                f,
                ", {} conic epigraph{}",
                self.hull_epigraphs.len(),
                plural(self.hull_epigraphs.len())
            )?;
        }
        if !self.hull_quadratic_fallbacks.is_empty() {
            write!(
                f,
                ", {} quadratic Hull fallback{}",
                self.hull_quadratic_fallbacks.len(),
                plural(self.hull_quadratic_fallbacks.len())
            )?;
            let losses = self.hull_quadratic_losses().count();
            if losses > 0 {
                write!(f, " ({losses} loss{})", if losses == 1 { "" } else { "es" })?;
            }
        }
        Ok(())
    }
}

fn plural(count: usize) -> &'static str {
    if count == 1 { "" } else { "s" }
}

impl fmt::Display for ReformulationDisplay<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let model = self.model;
        match self.report {
            Report::Sos(report) => {
                writeln!(f, "{report}")?;
                f.write_str("source: ")?;
                model.display_sos(report.source).fmt(f)?;
                writeln!(f)?;
                write_variables(f, model, report.generated_variables(model))?;
                write_rows(f, model, report.constraints.iter().map(|id| id.raw_id()))
            }
            Report::Indicator(report) => {
                writeln!(f, "{report}")?;
                f.write_str("source: ")?;
                model.display_indicator(report.source).fmt(f)?;
                writeln!(f)?;
                write_rows(f, model, report.constraints.iter().map(|id| id.raw_id()))
            }
            #[cfg(feature = "gdp")]
            Report::Gdp(report) => {
                writeln!(f, "{report}")?;
                write_variables(f, model, report.generated_variables(model))?;
                write_rows(
                    f,
                    model,
                    report.generated_rows.clone().map(|index| {
                        ConstraintId(u32::try_from(index).expect("constraint ID fits u32"))
                    }),
                )?;
                if !report.generated_soc_constraints.is_empty() {
                    writeln!(f, "cones")?;
                    for index in report.generated_soc_constraints.clone() {
                        let id = crate::SocConstraintId(
                            u32::try_from(index).expect("SOC constraint ID fits u32"),
                        );
                        write_line(f, &model.display_soc(id))?;
                    }
                }
                if !report.hull_quadratic_fallbacks.is_empty() {
                    writeln!(f, "hull fallbacks")?;
                    for fallback in &report.hull_quadratic_fallbacks {
                        writeln!(f, "  {}", fallback.display(model))?;
                    }
                }
                Ok(())
            }
        }
    }
}

fn write_variables<'model>(
    f: &mut fmt::Formatter<'_>,
    model: &'model ModelCore,
    variables: impl ExactSizeIterator<Item = std::cell::Ref<'model, crate::Variable>>,
) -> fmt::Result {
    if variables.len() == 0 {
        return Ok(());
    }
    writeln!(f, "vars")?;
    let arena = model.arena();
    for variable in variables {
        let (lower, upper) = variable.resolved_bounds(&arena);
        writeln!(f, "  {}: {}, [{lower}, {upper}]", variable.name, variable.domain)?;
    }
    Ok(())
}

fn write_rows(
    f: &mut fmt::Formatter<'_>,
    model: &ModelCore,
    rows: impl ExactSizeIterator<Item = ConstraintId>,
) -> fmt::Result {
    if rows.len() == 0 {
        return Ok(());
    }
    writeln!(f, "s.t.")?;
    for id in rows {
        write_line(f, &model.display_row(id))?;
    }
    Ok(())
}
