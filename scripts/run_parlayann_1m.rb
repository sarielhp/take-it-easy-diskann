#!/usr/bin/env ruby
# frozen_string_literal: true

require "fileutils"
require "optparse"

ROOT = File.expand_path("..", __dir__)
PARLAY_BIN = "/tmp/sariel/disk_ann/ParlayANN/algorithms/vamana/neighbors"
RES_DIR = File.join(ROOT, "results", "parlayann")
LOG_DIR = "/tmp/sariel/disk_ann/logs"

DATASETS = {
  "sift1m" => {
    base: "/tmp/sariel/disk_ann/data/sift/base.1M.fbin",
    query: "/tmp/sariel/disk_ann/data/sift/query.10K.fbin",
    gt: "/tmp/sariel/disk_ann/data/sift/gt.1M.ibin"
  },
  "deep1m" => {
    base: "/tmp/sariel/disk_ann/data/deep1b/base.10M.fbin",
    query: "/tmp/sariel/disk_ann/data/deep1b/query.public.10K.fbin",
    gt: "/tmp/sariel/disk_ann/data/deep1b/gt.1M.ibin"
  }
}.freeze

REGIMES = {
  "r64_a12" => [
    ["01_stock_c1",       { r: 64, l: 128, alpha: 1.2, passes: 1 }],
    ["02_stock_c2",       { r: 64, l: 128, alpha: 1.2, passes: 2 }],
    ["03_medoid_rand_c1", { r: 64, l: 128, alpha: 1.2, passes: 1, medoid_start: true }],
    ["04_c2f_c1",         { r: 64, l: 128, alpha: 1.2, passes: 1, order_mode: 1 }],
    ["06_hybrid_c1",        { r: 64, l: 128, alpha: 1.2, passes: 1, hybrid_k: 16 }],
    ["07_medoid_hybrid_c1", { r: 64, l: 128, alpha: 1.2, passes: 1, medoid_start: true, hybrid_k: 16 }],
    ["08_combo_c1",         { r: 64, l: 128, alpha: 1.2, passes: 1, order_mode: 1, hybrid_k: 16 }]
  ],
  "r48_a144" => [
    ["01_stock_c1", { r: 48, l: 88, alpha: 1.44, passes: 1 }],
    ["02_stock_c2", { r: 48, l: 88, alpha: 1.44, passes: 2 }],
    ["04_c2f_c1",   { r: 48, l: 88, alpha: 1.44, passes: 1, order_mode: 1 }],
    ["06_hybrid_c1",{ r: 48, l: 88, alpha: 1.44, passes: 1, hybrid_k: 12 }],
    ["08_combo_c1", { r: 48, l: 88, alpha: 1.44, passes: 1, order_mode: 1, hybrid_k: 12 }]
  ]
}.freeze

def parse_options(argv)
  opts = { datasets: %w[sift1m deep1m], regimes: %w[r64_a12 r48_a144], only: nil }
  OptionParser.new do |p|
    p.on("--datasets LIST", "Comma-separated datasets") { |v| opts[:datasets] = v.split(",") }
    p.on("--regimes LIST", "Comma-separated regimes") { |v| opts[:regimes] = v.split(",") }
    p.on("--only NAME", "Run only methods matching substring") { |v| opts[:only] = v }
  end.parse!(argv)
  opts
end

def build_cmd(ds, spec, res_path)
  cmd = [
    PARLAY_BIN,
    "-R", spec[:r].to_s,
    "-L", spec[:l].to_s,
    "-alpha", spec[:alpha].to_s,
    "-num_passes", spec[:passes].to_s,
    "-data_type", "float",
    "-dist_func", "Euclidian",
    "-k", "10",
    "-base_path", ds[:base],
    "-query_path", ds[:query],
    "-gt_path", ds[:gt],
    "-res_path", res_path
  ]
  cmd << "-medoid_start" if spec[:medoid_start]
  cmd.push("-order_mode", spec[:order_mode].to_s) if spec[:order_mode]
  cmd.push("-hybrid_k", spec[:hybrid_k].to_s) if spec[:hybrid_k]
  cmd
end

def run_single(tag, cmd, res_path, log_path)
  if File.exist?(res_path) && File.size(res_path).positive?
    puts "SKIP #{tag} (#{res_path} already exists)"
    return
  end

  env = {
    "PARLAY_NUM_THREADS" => "1",
    "OMP_NUM_THREADS" => "1",
    "OPENBLAS_NUM_THREADS" => "1"
  }
  t0 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
  puts "START #{tag} -> #{res_path}"
  $stdout.flush
  ok = system(env, *cmd, out: log_path, err: %i[child out])
  dt = Process.clock_gettime(Process::CLOCK_MONOTONIC) - t0
  raise "Run failed (#{tag}), see #{log_path}" unless ok

  puts format("DONE  %s in %.2fs (%.2f min)", tag, dt, dt / 60.0)
  $stdout.flush
end

def main
  FileUtils.mkdir_p(RES_DIR)
  FileUtils.mkdir_p(LOG_DIR)
  opts = parse_options(ARGV)

  opts[:datasets].each do |ds_name|
    ds = DATASETS.fetch(ds_name)
    opts[:regimes].each do |reg_name|
      REGIMES.fetch(reg_name).each do |method_name, spec|
        tag = "#{ds_name}_#{reg_name}_#{method_name}"
        next if opts[:only] && !tag.include?(opts[:only])

        res_path = File.join(RES_DIR, "#{tag}.csv")
        log_path = File.join(LOG_DIR, "#{tag}.log")
        run_single(tag, build_cmd(ds, spec, res_path), res_path, log_path)
      end
    end
  end
end

main
