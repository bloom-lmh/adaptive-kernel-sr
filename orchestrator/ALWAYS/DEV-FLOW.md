# DEV-FLOW

## Standard Loop

1. Restore context from the active program files.
2. Confirm the target branch:
   - Mainline benchmark improvement
   - Side research branch
   - Infrastructure / evaluation only
3. Make the smallest structural change that can test the hypothesis.
4. Run the smallest local verification needed:
   - unit tests
   - config smoke
   - forward pass
   - checkpoint load compatibility
5. If the change is training-related, note:
   - resume checkpoint
   - trainable modules
   - fairness status
   - expected win condition
6. Update program state files before ending the session.

## Preferred Mainline Strategy

- Start from the trusted single-stage ASRF best checkpoint.
- Prefer small, targeted, benchmark-safe structural upgrades over wide retraining.
- Treat server time as expensive. Do local stability work before launching new runs.

## Logging Discipline

- Record successful best metrics.
- Record failed branches and why they failed.
- Record whether a run is fair for public benchmark comparison.
