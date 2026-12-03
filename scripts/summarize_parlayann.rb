#!/usr/bin/env ruby
# frozen_string_literal: true

require "csv"
require "fileutils"

ROOT = File.expand_path("..", __dir__)
RES_DIR = File.join(ROOT, "results", "parlayann")
LOG_DIR = "/tmp/sariel/disk_ann/logs"

TARGETS = [0.90, 0.95, 0.98, 0.99].freeze

def parse_log(log_path)
  return { order_time: "-", build_cmps: "-" } unless File.exist?(log_path)

  txt = File.read(log_path)
  ord = txt[/Ordering time:\s*([\d.]+)/, 1]
  cmps = txt[/Build total dist cmps:\s*(\d+)/, 1]
  {
    order_time: ord ? format("%.2f", ord.to_f) : "0.00",
    build_cmps: cmps ? format("%.2fM", cmps.to_f / 1.0e6) : "-"
  }
end

def parse_csv_file(csv_path)
  rows = CSV.read(csv_path).reject(&:empty?)
  graph_row = rows[1]
  build_time = graph_row[3].to_f
  avg_deg = graph_row[4].to_f
  max_deg = graph_row[5].to_i

  points = rows[3..].map do |r|
    {
      bucket: r[1].to_f,
      recall: r[2].to_f,
      qps: r[3].to_f,
      avg_cmps: r[4].to_f
    }
  end
  { build_time: build_time, avg_deg: avg_deg, max_deg: max_deg, points: points }
end

def metric_at(points, target_recall)
  cand = points.select { |p| p[:recall] >= target_recall - 1e-6 }
  return nil if cand.empty?

  best = cand.max_by { |p| p[:qps] }
  { qps: best[:qps], cmps: best[:avg_cmps] }
end

def format_pct(val, base)
  return "-" if val.nil? || base.nil? || base <= 0.0

  pct = ((val - base) / base) * 100.0
  format("%+.1f%%", pct)
end

def collect_regime(ds_name, reg_name)
  prefix = "#{ds_name}_#{reg_name}_"
  Dir.glob(File.join(RES_DIR, "#{prefix}*.csv")).sort.map do |csv_path|
    method = File.basename(csv_path, ".csv").delete_prefix(prefix)
    log_path = File.join(LOG_DIR, "#{ds_name}_#{reg_name}_#{method}.log")
    data = parse_csv_file(csv_path).merge(parse_log(log_path))
    data[:method] = method
    TARGETS.each { |t| data[t] = metric_at(data[:points], t) }
    data
  end
end

def render_row(r, base1, base2)
  q95 = r[0.95]&.fetch(:qps)
  b1_q95 = base1&.fetch(0.95, nil)&.fetch(:qps, nil)
  b2_q95 = base2&.fetch(0.95, nil)&.fetch(:qps, nil)
  c95 = r[0.95]&.fetch(:cmps)
  b1_c95 = base1&.fetch(0.95, nil)&.fetch(:cmps, nil)

  cols = [
    "`#{r[:method]}`",
    format("%.2f", r[:build_time]),
    r[:order_time],
    r[:build_cmps],
    format("%.2f", r[:avg_deg]),
    r[:max_deg].to_s,
    r[0.90] ? format("%.0f", r[0.90][:qps]) : "-",
    q95 ? format("%.0f", q95) : "-",
    r[0.98] ? format("%.0f", r[0.98][:qps]) : "-",
    r[0.99] ? format("%.0f", r[0.99][:qps]) : "-",
    c95 ? format("%.0f", c95) : "-",
    r[0.98] ? format("%.0f", r[0.98][:cmps]) : "-",
    r[0.99] ? format("%.0f", r[0.99][:cmps]) : "-",
    format_pct(q95, b1_q95),
    format_pct(q95, b2_q95),
    format_pct(c95, b1_c95)
  ]
  "| #{cols.join(' | ')} |"
end

def render_regime(lines, ds_name, reg_name, rows)
  return if rows.empty?

  base1 = rows.find { |r| r[:method] == "01_stock_c1" }
  base2 = rows.find { |r| r[:method] == "02_stock_c2" }
  lines << "## Regime `#{reg_name}` (`#{ds_name}`)"
  lines << ""
  lines << "| Method | Build(s) | Order(s) | BuildCmps | AvgDeg | MaxDeg | QPS@90 | QPS@95 | QPS@98 | QPS@99 | Cmp@95 | Cmp@98 | Cmp@99 | QPS@95 vs c1 | QPS@95 vs c2 | Cmp@95 vs c1 |"
  lines << "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
  rows.each { |r| lines << render_row(r, base1, base2) }
  lines << ""
end

def summarize_dataset(ds_name)
  lines = ["# ParlayANN 1M Single-Threaded Summary: `#{ds_name.upcase}`", ""]
  lines << "- Execution: `PARLAY_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`"
  lines << "- Metric: `Euclidian` (`Float32`, AVX2+FMA), `k=10` over 10,000 queries"
  lines << ""

  %w[r64_a12 r48_a144].each do |reg_name|
    render_regime(lines, ds_name, reg_name, collect_regime(ds_name, reg_name))
  end

  out_path = File.join(ROOT, "results", "parlayann_#{ds_name}_summary.md")
  File.write(out_path, "#{lines.join("\n")}\n")
  puts "Wrote #{out_path}"
end

def main
  FileUtils.mkdir_p(File.join(ROOT, "results"))
  %w[sift1m deep1m].each { |ds| summarize_dataset(ds) }
end

main
