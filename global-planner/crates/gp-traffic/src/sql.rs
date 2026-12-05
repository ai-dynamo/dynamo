// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Guarded read-only DataFusion SQL query engine over traffic datasets.
//!
//! Enforces strict AST-level read-only validation (`SELECT` / `WITH ... SELECT`
//! only), blocks DDL/DML, multi-statement queries, external table functions and
//! file-path scans, caps returned rows (`max_rows` + `truncated`), and bounds
//! execution time.

use std::collections::BTreeSet;
use std::time::{Duration, Instant};

use datafusion::arrow::array::{
    Array, BooleanArray, Float32Array, Float64Array, Int8Array, Int16Array, Int32Array, Int64Array,
    LargeStringArray, RecordBatch, StringArray, StringViewArray, UInt8Array, UInt16Array,
    UInt32Array, UInt64Array,
};
use datafusion::arrow::datatypes::DataType;
use datafusion::arrow::util::display::array_value_to_string;
use datafusion::prelude::{SessionConfig, SessionContext};
use datafusion::sql::sqlparser::ast::{
    Expr, JoinConstraint, JoinOperator, Query, SelectItem, SetExpr, Statement, TableFactor,
    TableWithJoins,
};
use datafusion::sql::sqlparser::dialect::GenericDialect;
use datafusion::sql::sqlparser::parser::Parser;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::error::TrafficError;
use crate::source::TrafficSource;

/// Default maximum number of characters accepted in one SQL query string.
pub const DEFAULT_MAX_SQL_BYTES: usize = 32 * 1024;

/// External/IO function names strictly blocked inside expressions.
const BLOCKED_FUNCTIONS: &[&str] = &[
    "read_parquet",
    "read_csv",
    "read_json",
    "read_avro",
    "read_arrow",
    "parquet_scan",
    "csv_scan",
    "json_scan",
    "arrow_scan",
    "parquet_metadata",
    "glob",
    "http_get",
    "load_extension",
    "copy",
];

/// Guard policy applied to every agent-submitted SQL query.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct SqlQueryGuard {
    /// Maximum number of rows returned per query (`>= 1`). Queries producing
    /// more rows are truncated and flagged with `SqlQueryResult::truncated = true`.
    #[serde(default = "default_max_rows")]
    pub max_rows: usize,
    /// Query execution timeout in milliseconds (`>= 1`).
    #[serde(default = "default_timeout_ms")]
    pub timeout_ms: u64,
    /// Maximum SQL string length in bytes.
    #[serde(default = "default_max_sql_bytes")]
    pub max_sql_bytes: usize,
    /// Optional explicit allow-list of table names that queries may reference
    /// (CTEs declared inside `WITH` are always allowed). When empty, any
    /// non-path identifier registered in the engine is permitted.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub allowed_tables: BTreeSet<String>,
}

fn default_max_rows() -> usize {
    500
}

fn default_timeout_ms() -> u64 {
    10_000
}

fn default_max_sql_bytes() -> usize {
    DEFAULT_MAX_SQL_BYTES
}

impl Default for SqlQueryGuard {
    fn default() -> Self {
        Self {
            max_rows: default_max_rows(),
            timeout_ms: default_timeout_ms(),
            max_sql_bytes: default_max_sql_bytes(),
            allowed_tables: BTreeSet::new(),
        }
    }
}

impl SqlQueryGuard {
    pub fn with_allowed_table(mut self, table_name: impl Into<String>) -> Self {
        self.allowed_tables
            .insert(table_name.into().to_ascii_lowercase());
        self
    }

    /// Parses and validates `sql` at the AST level before DataFusion sees it.
    pub fn validate_sql(&self, sql: &str) -> Result<(), TrafficError> {
        if self.max_rows == 0 {
            return Err(TrafficError::InvalidConfig(
                "SqlQueryGuard::max_rows must be >= 1".to_owned(),
            ));
        }
        if self.timeout_ms == 0 {
            return Err(TrafficError::InvalidConfig(
                "SqlQueryGuard::timeout_ms must be >= 1".to_owned(),
            ));
        }
        let trimmed = sql.trim();
        if trimmed.is_empty() {
            return Err(TrafficError::SqlGuardRejected(
                "SQL query must not be empty".to_owned(),
            ));
        }
        if trimmed.len() > self.max_sql_bytes {
            return Err(TrafficError::SqlGuardRejected(format!(
                "SQL query exceeds maximum length of {} bytes",
                self.max_sql_bytes
            )));
        }

        let dialect = GenericDialect {};
        let statements = Parser::parse_sql(&dialect, trimmed)
            .map_err(|e| TrafficError::SqlGuardRejected(format!("SQL parse error: {e}")))?;

        if statements.len() != 1 {
            return Err(TrafficError::SqlGuardRejected(format!(
                "only a single read-only SELECT statement is allowed, got {} statements",
                statements.len()
            )));
        }

        match &statements[0] {
            Statement::Query(query) => {
                let mut visible_ctes = BTreeSet::new();
                self.validate_query(query, &mut visible_ctes)?;
                Ok(())
            }
            other => Err(TrafficError::SqlGuardRejected(format!(
                "only read-only SELECT / WITH ... SELECT queries are allowed; rejected `{}`",
                statement_kind(other)
            ))),
        }
    }

    fn validate_query(
        &self,
        query: &Query,
        visible_ctes: &mut BTreeSet<String>,
    ) -> Result<(), TrafficError> {
        let mut added_ctes = Vec::new();
        if let Some(with) = &query.with {
            for cte in &with.cte_tables {
                self.validate_query(&cte.query, visible_ctes)?;
                let cte_name = cte.alias.name.value.to_ascii_lowercase();
                if visible_ctes.insert(cte_name.clone()) {
                    added_ctes.push(cte_name);
                }
            }
        }

        self.validate_set_expr(&query.body, visible_ctes)?;

        if let Some(order_by) = &query.order_by
            && let datafusion::sql::sqlparser::ast::OrderByKind::Expressions(exprs) = &order_by.kind
        {
            for item in exprs {
                self.validate_expr(&item.expr, visible_ctes)?;
            }
        }

        for cte_name in added_ctes {
            visible_ctes.remove(&cte_name);
        }
        Ok(())
    }

    fn validate_set_expr(
        &self,
        body: &SetExpr,
        visible_ctes: &mut BTreeSet<String>,
    ) -> Result<(), TrafficError> {
        match body {
            SetExpr::Select(select) => {
                if select.into.is_some() {
                    return Err(TrafficError::SqlGuardRejected(
                        "SELECT INTO is not permitted".to_owned(),
                    ));
                }
                for table in &select.from {
                    self.validate_table_with_joins(table, visible_ctes)?;
                }
                for item in &select.projection {
                    match item {
                        SelectItem::UnnamedExpr(expr)
                        | SelectItem::ExprWithAlias { expr, .. }
                        | SelectItem::ExprWithAliases { expr, .. } => {
                            self.validate_expr(expr, visible_ctes)?;
                        }
                        SelectItem::QualifiedWildcard(_, _) | SelectItem::Wildcard(_) => {}
                    }
                }
                if let Some(selection) = &select.selection {
                    self.validate_expr(selection, visible_ctes)?;
                }
                if let Some(having) = &select.having {
                    self.validate_expr(having, visible_ctes)?;
                }
                if let Some(qualify) = &select.qualify {
                    self.validate_expr(qualify, visible_ctes)?;
                }
                Ok(())
            }
            SetExpr::Query(subquery) => self.validate_query(subquery, visible_ctes),
            SetExpr::SetOperation { left, right, .. } => {
                self.validate_set_expr(left, visible_ctes)?;
                self.validate_set_expr(right, visible_ctes)
            }
            SetExpr::Values(values) => {
                for row in &values.rows {
                    for expr in row.iter() {
                        self.validate_expr(expr, visible_ctes)?;
                    }
                }
                Ok(())
            }
            other => Err(TrafficError::SqlGuardRejected(format!(
                "unsupported query clause in read-only mode: {other}"
            ))),
        }
    }

    fn validate_table_with_joins(
        &self,
        twj: &TableWithJoins,
        visible_ctes: &mut BTreeSet<String>,
    ) -> Result<(), TrafficError> {
        self.validate_table_factor(&twj.relation, visible_ctes)?;
        for join in &twj.joins {
            self.validate_table_factor(&join.relation, visible_ctes)?;
            let constraint = match &join.join_operator {
                JoinOperator::Join(c)
                | JoinOperator::Inner(c)
                | JoinOperator::Left(c)
                | JoinOperator::LeftOuter(c)
                | JoinOperator::Right(c)
                | JoinOperator::RightOuter(c)
                | JoinOperator::FullOuter(c)
                | JoinOperator::Semi(c)
                | JoinOperator::LeftSemi(c)
                | JoinOperator::RightSemi(c)
                | JoinOperator::Anti(c)
                | JoinOperator::LeftAnti(c)
                | JoinOperator::RightAnti(c)
                | JoinOperator::StraightJoin(c) => Some(c),
                _ => None,
            };
            if let Some(JoinConstraint::On(expr)) = constraint {
                self.validate_expr(expr, visible_ctes)?;
            }
        }
        Ok(())
    }

    fn validate_table_factor(
        &self,
        factor: &TableFactor,
        visible_ctes: &mut BTreeSet<String>,
    ) -> Result<(), TrafficError> {
        match factor {
            TableFactor::Table { name, args, .. } => {
                if args.is_some() {
                    return Err(TrafficError::SqlGuardRejected(format!(
                        "table-valued function `{name}` is not permitted"
                    )));
                }
                let raw = name.to_string();
                let lowered = raw.to_ascii_lowercase();
                if is_external_path_or_schema(&lowered) {
                    return Err(TrafficError::SqlGuardRejected(format!(
                        "external file or system table reference `{raw}` is not permitted"
                    )));
                }
                let unquoted = name
                    .0
                    .iter()
                    .map(|part| part.to_string().trim_matches('"').to_ascii_lowercase())
                    .collect::<Vec<_>>()
                    .join(".");
                if !visible_ctes.contains(&unquoted)
                    && !self.allowed_tables.is_empty()
                    && !self.allowed_tables.contains(&unquoted)
                {
                    return Err(TrafficError::SqlGuardRejected(format!(
                        "table `{raw}` is not in allowed read-only tables {:?}",
                        self.allowed_tables
                    )));
                }
                Ok(())
            }
            TableFactor::Derived { subquery, .. } => self.validate_query(subquery, visible_ctes),
            TableFactor::NestedJoin {
                table_with_joins, ..
            } => self.validate_table_with_joins(table_with_joins, visible_ctes),
            other => Err(TrafficError::SqlGuardRejected(format!(
                "table factor `{other}` is not permitted in read-only traffic queries"
            ))),
        }
    }

    fn validate_expr(
        &self,
        expr: &Expr,
        visible_ctes: &mut BTreeSet<String>,
    ) -> Result<(), TrafficError> {
        match expr {
            Expr::Function(func) => {
                let name = func.name.to_string().to_ascii_lowercase();
                if BLOCKED_FUNCTIONS.contains(&name.as_str()) {
                    return Err(TrafficError::SqlGuardRejected(format!(
                        "function `{name}` is not permitted in read-only traffic queries"
                    )));
                }
                if let datafusion::sql::sqlparser::ast::FunctionArguments::List(arg_list) =
                    &func.args
                {
                    for arg in &arg_list.args {
                        if let datafusion::sql::sqlparser::ast::FunctionArg::Unnamed(
                            datafusion::sql::sqlparser::ast::FunctionArgExpr::Expr(inner),
                        )
                        | datafusion::sql::sqlparser::ast::FunctionArg::Named {
                            arg: datafusion::sql::sqlparser::ast::FunctionArgExpr::Expr(inner),
                            ..
                        } = arg
                        {
                            self.validate_expr(inner, visible_ctes)?;
                        }
                    }
                }
                Ok(())
            }
            Expr::Subquery(q) | Expr::Exists { subquery: q, .. } => {
                self.validate_query(q, visible_ctes)
            }
            Expr::InSubquery { expr, subquery, .. } => {
                self.validate_expr(expr, visible_ctes)?;
                self.validate_query(subquery, visible_ctes)
            }
            Expr::BinaryOp { left, right, .. } => {
                self.validate_expr(left, visible_ctes)?;
                self.validate_expr(right, visible_ctes)
            }
            Expr::UnaryOp { expr, .. }
            | Expr::Nested(expr)
            | Expr::IsNull(expr)
            | Expr::IsNotNull(expr)
            | Expr::Cast { expr, .. } => self.validate_expr(expr, visible_ctes),
            Expr::Between {
                expr, low, high, ..
            } => {
                self.validate_expr(expr, visible_ctes)?;
                self.validate_expr(low, visible_ctes)?;
                self.validate_expr(high, visible_ctes)
            }
            Expr::InList { expr, list, .. } => {
                self.validate_expr(expr, visible_ctes)?;
                for item in list {
                    self.validate_expr(item, visible_ctes)?;
                }
                Ok(())
            }
            Expr::Case {
                operand,
                conditions,
                else_result,
                ..
            } => {
                if let Some(op) = operand {
                    self.validate_expr(op, visible_ctes)?;
                }
                for branch in conditions {
                    self.validate_expr(&branch.condition, visible_ctes)?;
                    self.validate_expr(&branch.result, visible_ctes)?;
                }
                if let Some(else_expr) = else_result {
                    self.validate_expr(else_expr, visible_ctes)?;
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }
}

fn statement_kind(stmt: &Statement) -> &'static str {
    match stmt {
        Statement::Insert(_) => "INSERT",
        Statement::Update(_) => "UPDATE",
        Statement::Delete(_) => "DELETE",
        Statement::Drop { .. } => "DROP",
        Statement::CreateTable(_)
        | Statement::CreateView { .. }
        | Statement::CreateIndex(_)
        | Statement::CreateSchema { .. }
        | Statement::CreateDatabase { .. }
        | Statement::CreateFunction(_) => "CREATE",
        Statement::AlterTable(_) | Statement::AlterView { .. } | Statement::AlterIndex { .. } => {
            "ALTER"
        }
        Statement::Copy { .. } => "COPY",
        Statement::AttachDatabase { .. } | Statement::AttachDuckDBDatabase { .. } => "ATTACH",
        Statement::Set(_) => "SET",
        Statement::Truncate { .. } => "TRUNCATE",
        Statement::Explain { .. } => "EXPLAIN",
        _ => "NON-SELECT",
    }
}

fn is_external_path_or_schema(lowered: &str) -> bool {
    lowered.contains('/')
        || lowered.contains('\\')
        || lowered.contains("://")
        || lowered.starts_with("information_schema.")
        || lowered.starts_with("pg_catalog.")
        || lowered.ends_with(".parquet")
        || lowered.ends_with(".jsonl")
        || lowered.ends_with(".json")
        || lowered.ends_with(".csv")
        || lowered.ends_with(".arrow")
        || lowered.ends_with(".parquet'")
        || lowered.ends_with(".csv'")
        || lowered.ends_with(".json'")
        || lowered.ends_with(".jsonl'")
}

/// Column metadata in [`SqlQueryResult`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct SqlColumnMeta {
    pub name: String,
    pub data_type: String,
}

/// Structured JSON-serializable output of [`TrafficSqlEngine::query`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SqlQueryResult {
    pub columns: Vec<SqlColumnMeta>,
    /// Row-major values aligned with `columns`.
    pub rows: Vec<Vec<serde_json::Value>>,
    pub row_count: usize,
    pub truncated: bool,
    pub elapsed_ms: u64,
}

/// Guarded read-only DataFusion SQL query engine over one or more registered
/// [`TrafficSource`] tables.
pub struct TrafficSqlEngine {
    ctx: SessionContext,
    guard: SqlQueryGuard,
}

impl TrafficSqlEngine {
    /// Creates an empty hardened DataFusion engine with `information_schema`
    /// disabled.
    pub fn new(guard: SqlQueryGuard) -> Self {
        let config = SessionConfig::new().with_information_schema(false);
        let ctx = SessionContext::new_with_config(config);
        Self { ctx, guard }
    }

    /// Registers a [`TrafficSource`] under `table_name` and adds it to the
    /// guard's allowed table set.
    pub async fn register_source(
        &mut self,
        table_name: &str,
        source: &dyn TrafficSource,
    ) -> Result<(), TrafficError> {
        source.register_in_datafusion(&self.ctx, table_name).await?;
        self.guard
            .allowed_tables
            .insert(table_name.to_ascii_lowercase());
        Ok(())
    }

    /// Convenience constructor registering a single [`TrafficSource`] under
    /// `table_name` (typically `"traffic"`).
    pub async fn from_source(
        source: &dyn TrafficSource,
        table_name: &str,
        guard: SqlQueryGuard,
    ) -> Result<Self, TrafficError> {
        let mut engine = Self::new(guard);
        engine.register_source(table_name, source).await?;
        Ok(engine)
    }

    pub fn guard(&self) -> &SqlQueryGuard {
        &self.guard
    }

    /// Validates `sql` with [`SqlQueryGuard`], executes it within `timeout_ms`,
    /// enforces `max_rows` (setting `truncated`), and returns structured JSON.
    pub async fn query(&self, sql: &str) -> Result<SqlQueryResult, TrafficError> {
        self.guard.validate_sql(sql)?;

        let started = Instant::now();
        let max_rows = self.guard.max_rows;
        let timeout_ms = self.guard.timeout_ms;

        let exec_fut = async {
            let df = self.ctx.sql(sql).await?;
            let schema = df.schema().as_arrow().clone();
            let limited = df.limit(0, Some(max_rows.saturating_add(1)))?;
            let batches = limited.collect().await?;
            Ok::<_, TrafficError>((schema, batches))
        };

        let (schema, batches) = tokio::time::timeout(Duration::from_millis(timeout_ms), exec_fut)
            .await
            .map_err(|_| TrafficError::SqlTimeout { timeout_ms })??;

        let columns: Vec<SqlColumnMeta> = schema
            .fields()
            .iter()
            .map(|f| SqlColumnMeta {
                name: f.name().clone(),
                data_type: format!("{}", f.data_type()),
            })
            .collect();

        let mut rows = Vec::new();
        let mut truncated = false;
        'outer: for batch in &batches {
            for row_idx in 0..batch.num_rows() {
                if rows.len() >= max_rows {
                    truncated = true;
                    break 'outer;
                }
                rows.push(extract_json_row(batch, row_idx)?);
            }
        }

        let row_count = rows.len();
        let elapsed_ms = started.elapsed().as_millis() as u64;

        Ok(SqlQueryResult {
            columns,
            rows,
            row_count,
            truncated,
            elapsed_ms,
        })
    }
}

fn extract_json_row(
    batch: &RecordBatch,
    row_idx: usize,
) -> Result<Vec<serde_json::Value>, TrafficError> {
    let mut row = Vec::with_capacity(batch.num_columns());
    for col in batch.columns() {
        row.push(arrow_value_to_json(col.as_ref(), row_idx)?);
    }
    Ok(row)
}

fn arrow_value_to_json(col: &dyn Array, row_idx: usize) -> Result<serde_json::Value, TrafficError> {
    if col.is_null(row_idx) {
        return Ok(serde_json::Value::Null);
    }
    let val = match col.data_type() {
        DataType::Boolean => serde_json::Value::Bool(
            col.as_any()
                .downcast_ref::<BooleanArray>()
                .expect("checked BooleanArray")
                .value(row_idx),
        ),
        DataType::Int8 => serde_json::json!(
            col.as_any()
                .downcast_ref::<Int8Array>()
                .expect("checked Int8Array")
                .value(row_idx)
        ),
        DataType::Int16 => serde_json::json!(
            col.as_any()
                .downcast_ref::<Int16Array>()
                .expect("checked Int16Array")
                .value(row_idx)
        ),
        DataType::Int32 => serde_json::json!(
            col.as_any()
                .downcast_ref::<Int32Array>()
                .expect("checked Int32Array")
                .value(row_idx)
        ),
        DataType::Int64 => serde_json::json!(
            col.as_any()
                .downcast_ref::<Int64Array>()
                .expect("checked Int64Array")
                .value(row_idx)
        ),
        DataType::UInt8 => serde_json::json!(
            col.as_any()
                .downcast_ref::<UInt8Array>()
                .expect("checked UInt8Array")
                .value(row_idx)
        ),
        DataType::UInt16 => serde_json::json!(
            col.as_any()
                .downcast_ref::<UInt16Array>()
                .expect("checked UInt16Array")
                .value(row_idx)
        ),
        DataType::UInt32 => serde_json::json!(
            col.as_any()
                .downcast_ref::<UInt32Array>()
                .expect("checked UInt32Array")
                .value(row_idx)
        ),
        DataType::UInt64 => serde_json::json!(
            col.as_any()
                .downcast_ref::<UInt64Array>()
                .expect("checked UInt64Array")
                .value(row_idx)
        ),
        DataType::Float32 => {
            let f = col
                .as_any()
                .downcast_ref::<Float32Array>()
                .expect("checked Float32Array")
                .value(row_idx) as f64;
            serde_json::Number::from_f64(f)
                .map_or(serde_json::Value::Null, serde_json::Value::Number)
        }
        DataType::Float64 => {
            let f = col
                .as_any()
                .downcast_ref::<Float64Array>()
                .expect("checked Float64Array")
                .value(row_idx);
            serde_json::Number::from_f64(f)
                .map_or(serde_json::Value::Null, serde_json::Value::Number)
        }
        DataType::Utf8 => serde_json::Value::String(
            col.as_any()
                .downcast_ref::<StringArray>()
                .expect("checked StringArray")
                .value(row_idx)
                .to_owned(),
        ),
        DataType::LargeUtf8 => serde_json::Value::String(
            col.as_any()
                .downcast_ref::<LargeStringArray>()
                .expect("checked LargeStringArray")
                .value(row_idx)
                .to_owned(),
        ),
        DataType::Utf8View => serde_json::Value::String(
            col.as_any()
                .downcast_ref::<StringViewArray>()
                .expect("checked StringViewArray")
                .value(row_idx)
                .to_owned(),
        ),
        _ => serde_json::Value::String(array_value_to_string(col, row_idx)?),
    };
    Ok(val)
}
