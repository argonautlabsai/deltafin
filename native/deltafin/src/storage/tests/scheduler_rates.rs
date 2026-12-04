//! Isolated storage regression included only by the test configuration.

use super::*;

#[test]
fn disk_scheduler_keeps_defaults_for_nonfinite_costs() {
    const ISOLATED: &str = "DELTAFIN_TEST_DISK_COSTS";
    if std::env::var_os(ISOLATED).is_none() {
        // Scheduler tuning is latched per process.
        let result = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "storage::tests::scheduler_rates::disk_scheduler_keeps_defaults_for_nonfinite_costs",
            ])
            .env(ISOLATED, "1")
            .env("K3_SPLIT_ETA_GBPS", "inf,NaN,-inf,12.5")
            .env("K3_TIER_BW", "inf,NaN,8")
            .env("K3_MIRROR_BIAS", "internal:NaN,K3C:inf,K3B:-inf,K3A:1.5")
            .output()
            .unwrap();
        assert!(
            result.status.success()
                && String::from_utf8_lossy(&result.stdout).contains("1 passed"),
            "{}\n{}",
            String::from_utf8_lossy(&result.stdout),
            String::from_utf8_lossy(&result.stderr)
        );
        return;
    }
    assert_eq!(*split_eta_rates(), [5.6, 5.6, 5.6, 12.5]);
    assert_eq!(tier_bandwidth(), [7.01, 5.63, 8.0]);
    assert_eq!(mirror_bias_report(), [1.0, 1.0, 1.0, 1.5]);
}
