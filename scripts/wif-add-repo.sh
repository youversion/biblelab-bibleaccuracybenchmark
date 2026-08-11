#!/usr/bin/env bash
# Let the WIF deploy identity accept the repo at its new path, BEFORE the first
# deploy from it, so there is no window where beta/release deploys fail.
#
# The repo now lives at youversion/biblelab-bibleaccuracybenchmark, created fresh
# rather than transferred: a transfer into an org does NOT carry admin that came
# from the source org, and it left nobody able to administer the result. Creating
# a repo DOES make the creator an admin, which is how control was regained.
#
#   scripts/wif-add-repo.sh
#
# Two places pin the repo path, and a transfer breaks BOTH — the deploy job fails
# at the auth step with "unable to acquire impersonated credentials", which looks
# like a broken workflow rather than a renamed repo:
#
#   1. the provider's attribute condition, which gates which repository may mint
#      a token at all;
#   2. the service account's workloadIdentityUser binding, whose principalSet
#      names the repository explicitly.
#
# Both changes here are ADDITIVE: old and new paths are accepted at once, so this
# is safe to run before the transfer and leaves a working rollback. Once a deploy
# has gone green under the new name, run this again with PRUNE=1 to drop the old
# path.
set -euo pipefail

PROJECT=biblelabs-222720
PROJNUM=424554024955
POOL=github-pool
PROVIDER=bible-bench
CI_SA="bible-bench-ci-deploy@${PROJECT}.iam.gserviceaccount.com"

# The repo this identity should deploy from.
NEW_REPO="youversion/biblelab-bibleaccuracybenchmark"

# Every path this repo has previously answered to. All are still accepted by
# default, so nothing that works today stops working; PRUNE=1 removes them.
# They accumulated for a reason worth remembering: the original org, then the
# transfer that lost admin, then a first creation under a misspelled name.
LEGACY_REPOS="YouVersion-Innovation-Lab/bible-accuracy-benchmark
youversion/biblelab-bible-accuracy-benchmark
youversion/biblab-bibleaccuracybenchmark"

BRANCHES="(assertion.ref=='refs/heads/beta' || assertion.ref=='refs/heads/release')"

if [ "${PRUNE:-0}" = "1" ]; then
  COND="assertion.repository=='${NEW_REPO}' && ${BRANCHES}"
  echo ">> pruning: only ${NEW_REPO} will be accepted"
else
  ALT=""
  for r in $LEGACY_REPOS; do ALT="${ALT} || assertion.repository=='${r}'"; done
  COND="(assertion.repository=='${NEW_REPO}'${ALT}) && ${BRANCHES}"
  echo ">> additive: ${NEW_REPO} plus $(echo "$LEGACY_REPOS" | wc -l | tr -d ' ') legacy path(s)"
fi

echo ">> 1/2 provider attribute condition"
gcloud iam workload-identity-pools providers update-oidc "$PROVIDER" \
  --project "$PROJECT" --location global --workload-identity-pool "$POOL" \
  --attribute-condition "$COND"

echo ">> 2/2 service-account binding for the new path"
gcloud iam service-accounts add-iam-policy-binding "$CI_SA" \
  --project "$PROJECT" --role roles/iam.workloadIdentityUser \
  --member "principalSet://iam.googleapis.com/projects/${PROJNUM}/locations/global/workloadIdentityPools/${POOL}/attribute.repository/${NEW_REPO}" \
  >/dev/null

if [ "${PRUNE:-0}" = "1" ]; then
  for r in $LEGACY_REPOS; do
    echo ">> removing binding for ${r}"
    gcloud iam service-accounts remove-iam-policy-binding "$CI_SA" \
      --project "$PROJECT" --role roles/iam.workloadIdentityUser \
      --member "principalSet://iam.googleapis.com/projects/${PROJNUM}/locations/global/workloadIdentityPools/${POOL}/attribute.repository/${r}" \
      >/dev/null 2>&1 || echo "   (already gone)"
  done
fi

echo ">> condition now:"
gcloud iam workload-identity-pools providers describe "$PROVIDER" \
  --project "$PROJECT" --location global --workload-identity-pool "$POOL" \
  --format='value(attributeCondition)'
echo ">> paths bound to the deploy identity:"
gcloud iam service-accounts get-iam-policy "$CI_SA" --project "$PROJECT" \
  --format='value(bindings.members)' | tr ';' '\n' | grep -o 'attribute.repository/.*' \
  | sed 's|attribute.repository/|   |' || true
echo ">> Done."
