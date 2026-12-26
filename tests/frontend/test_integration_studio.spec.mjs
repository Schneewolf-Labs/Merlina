import { test, expect } from '@playwright/test';

test.describe('Studio workflow', () => {
    test('studio typography is served locally and loads successfully', async ({ page }) => {
        await page.goto('/');
        const fonts = await page.evaluate(async () => {
            await document.fonts.ready;
            return [...document.fonts].map(font => ({ name: font.family, status: font.status }));
        });
        expect(fonts).toEqual(expect.arrayContaining([
            { name: 'Nunito', status: 'loaded' },
            { name: 'Nunito Sans', status: 'loaded' },
        ]));
    });

    test('optional model access and compute controls expand on demand', async ({ page }) => {
        await page.goto('/');
        await expect(page.locator('#hf-token-preload')).toBeHidden();
        await page.locator('.model-access summary').click();
        await expect(page.getByLabel('HuggingFace Token', { exact: true }).first()).toBeVisible();
        await expect(page.locator('#gpu-selection')).toBeHidden();
        await page.locator('#compute-settings summary').click();
        await expect(page.locator('#gpu-selection')).toBeVisible();
        await page.locator('#refresh-gpu-button').click();
        await expect(page.locator('#gpu-list-container')).toContainText('No CUDA Available');
        await page.locator('#multi-gpu-strategy').selectOption('single');
        await page.locator('#compute-settings summary').click();
        await page.locator('#compute-settings summary').click();
        await expect(page.locator('#multi-gpu-strategy')).toHaveValue('single');
    });

    test('recipe summary responds to programmatic configuration changes', async ({ page }) => {
        await page.goto('/');
        await page.evaluate(() => {
            const base = document.getElementById('base-model');
            base.value = 'saved/model';
            base.dispatchEvent(new Event('change'));
            const lora = document.getElementById('use-lora');
            lora.checked = false;
            lora.dispatchEvent(new Event('change'));
        });
        await expect(page.locator('#summary-model')).toHaveText('saved/model');
        await expect(page.locator('#summary-adaptation')).toHaveText('Full fine-tuning');
    });

    test('setup actions keep form values and the live recipe in sync', async ({ page }) => {
        await page.goto('/');
        await page.locator('#base-model').fill('my-org/my-model');
        await expect(page.locator('#summary-model')).toHaveText('my-org/my-model');
        await page.getByRole('button', { name: 'Continue to dataset' }).click();
        await expect(page.locator('#dataset-section')).toBeVisible();
        await expect(page.locator('#dataset-section h2')).toBeFocused();
        await page.locator('#training-mode').selectOption('sft');
        await page.locator('#add-dataset-btn').click();
        await expect(page.locator('#summary-datasets')).toHaveText('2 datasets');
        await expect(page.locator('#summary-method')).toHaveText('SFT');
        await page.getByRole('button', { name: 'Continue to training' }).click();
        await expect(page.locator('#training-mode-config')).toHaveValue('sft');
        await page.locator('#use-lora').uncheck();
        await expect(page.locator('#summary-adaptation')).toHaveText('Full fine-tuning');
        await page.locator('[data-section="model-section"]').click();
        await expect(page.locator('#base-model')).toHaveValue('my-org/my-model');
    });

    test('deep links and browser history restore the active workspace', async ({ page }) => {
        await page.goto('/#export-section');
        await expect(page.locator('#export-section')).toBeVisible();
        await expect(page.locator('#setup-summary')).toBeHidden();
        await expect(page.locator('[data-section="export-section"]')).toHaveAttribute('aria-current', 'page');
        await page.locator('[data-section="inference-section"]').click();
        await expect(page.locator('#current-page-label')).toHaveText('Playground');
        await page.goBack();
        await expect(page.locator('#export-section')).toBeVisible();
        await page.reload();
        await expect(page.locator('#export-section')).toBeVisible();
    });

    test('jobs empty state leads back into setup', async ({ page }) => {
        await page.route('**/jobs', route => route.fulfill({ json: {} }));
        await page.goto('/#jobs-section');
        await expect(page.getByRole('heading', { name: 'Your next creation starts here' })).toBeVisible();
        await page.getByRole('button', { name: 'Create a training run' }).click();
        await expect(page.locator('#model-section')).toBeVisible();
    });

    test.describe('sidebar job indicator', () => {
        const chip = '#jobs-running-chip';
        const alert = '#jobs-failed-badge';
        let jobs;

        test.beforeEach(async ({ page }) => {
            jobs = {};
            await page.clock.install();
            await page.route('**/jobs', route => route.fulfill({ json: jobs }));
        });

        test('counts running jobs and follows changes without a reload', async ({ page }) => {
            jobs = {
                a: { status: 'training', progress: 0.4, name: 'one' },
                b: { status: 'caching_embeddings', progress: 0.1, name: 'two' },
                c: { status: 'queued', progress: 0, name: 'three' },
                d: { status: 'completed', progress: 1, name: 'four' },
            };
            await page.goto('/');
            await expect(page.locator(chip)).toHaveText('2');
            await expect(page.locator(alert)).toBeHidden();
            await expect(page.getByRole('button', { name: /Jobs.*2 running, 1 queued/ })).toBeVisible();

            for (const id of ['a', 'b', 'c']) jobs[id].status = 'completed';
            await page.clock.runFor(6000);
            await expect(page.locator(chip)).toBeHidden();
        });

        test('a failure stays flagged until Jobs is opened, then stays cleared', async ({ page }) => {
            jobs = { a: { status: 'training', progress: 0.4, name: 'one' } };
            await page.goto('/');
            await expect(page.locator(chip)).toHaveText('1');

            jobs.a.status = 'failed';
            await page.clock.runFor(6000);
            await expect(page.locator(alert)).toBeVisible();
            await expect(page.locator(chip)).toBeHidden();
            await page.reload();
            await expect(page.locator(alert)).toBeVisible();

            await page.locator('[data-section="jobs-section"]').click();
            await expect(page.locator('.job-card .job-status-badge')).toHaveText('failed');
            await expect(page.locator(alert)).toBeHidden();

            await page.locator('[data-section="model-section"]').click();
            await page.reload();
            await expect(page.locator('.job-card')).toHaveCount(1);
            await expect(page.locator(alert)).toBeHidden();

            jobs = { b: { status: 'failed', progress: 0, name: 'two' }, ...jobs };
            await page.clock.runFor(6000);
            await expect(page.locator(alert)).toBeVisible();
        });

        test('a failed Hub upload is flagged even though the run completed', async ({ page }) => {
            jobs = { a: { status: 'uploading', progress: 0.95, name: 'one', upload_error: null } };
            await page.goto('/');
            await expect(page.locator(chip)).toHaveText('1');

            jobs.a = { ...jobs.a, status: 'completed', progress: 1, upload_error: '403 Forbidden' };
            await page.clock.runFor(6000);
            await expect(page.locator(alert)).toBeVisible();

            await page.locator('[data-section="jobs-section"]').click();
            await expect(page.locator('.job-upload-badge')).toBeVisible();
            await expect(page.locator(alert)).toBeHidden();

            // Retrying clears the error; a second failure is news again.
            await page.locator('[data-section="model-section"]').click();
            jobs.a = { ...jobs.a, status: 'uploading', upload_error: null };
            await page.clock.runFor(6000);
            await expect(page.locator(chip)).toHaveText('1');
            await expect(page.locator('.job-upload-badge')).toHaveAttribute('hidden', '');
            jobs.a = { ...jobs.a, status: 'completed', upload_error: '403 Forbidden' };
            await page.clock.runFor(6000);
            await expect(page.locator(alert)).toBeVisible();
        });

        test('a remote push that is still retrying is flagged, and again if it is lost', async ({ page }) => {
            jobs = { a: { status: 'uploading', progress: 0.9, name: 'one', upload_error: '403 quota' } };
            await page.goto('/');
            await expect(page.locator(chip)).toHaveText('1');
            await expect(page.locator(alert)).toBeVisible();
            await page.locator('[data-section="jobs-section"]').click();
            await expect(page.locator(alert)).toBeHidden();

            await page.locator('[data-section="model-section"]').click();
            jobs.a = { ...jobs.a, status: 'failed' };
            await page.clock.runFor(6000);
            await expect(page.locator(alert)).toBeVisible();
        });

        test('a job modal that was dismissed does not count as seeing the failure', async ({ page }) => {
            jobs = { a: { status: 'training', progress: 0.4, name: 'one' } };
            await page.goto('/#jobs-section');
            await page.locator('.job-card h4').click();
            await expect(page.locator('#job-modal')).toBeVisible();
            await page.keyboard.press('Escape');
            await page.locator('[data-section="model-section"]').click();

            jobs.a.status = 'failed';
            await page.clock.runFor(6000);
            await expect(page.locator(alert)).toBeVisible();
        });

        test('is on screen in the phone nav without scrolling', async ({ page }) => {
            await page.setViewportSize({ width: 390, height: 844 });
            jobs = {
                a: { status: 'training', progress: 0.4, name: 'one' },
                b: { status: 'failed', progress: 0.2, name: 'two' },
            };
            await page.goto('/');
            await expect(page.locator(chip)).toBeInViewport({ ratio: 1 });
            await expect(page.locator(alert)).toBeInViewport({ ratio: 1 });
        });

        test('background refresh updates cards in place', async ({ page }) => {
            jobs = { a: { status: 'training', progress: 0.4, name: 'one' } };
            await page.goto('/#jobs-section');
            const remove = page.locator('.delete-job-btn');
            await remove.focus();
            jobs.a.progress = 0.8;
            await page.clock.runFor(6000);
            await expect(page.locator('.job-card .progress-text')).toHaveText('80%');
            await expect(remove).toBeFocused();
        });
    });

    for (const theme of ['light', 'dark']) {
        test(`all workspaces fit a phone in ${theme} mode`, async ({ page }) => {
            await page.setViewportSize({ width: 390, height: 844 });
            await page.addInitScript(value => localStorage.setItem('merlina-theme', value), theme);
            await page.goto('/');
            for (const section of ['model', 'dataset', 'config', 'jobs', 'inference', 'export', 'cleanup']) {
                const nav = page.locator(`[data-section="${section}-section"]`);
                await nav.click();
                await expect(nav).toHaveAttribute('aria-current', 'page');
                await expect(page.locator(`#${section}-section`)).toBeVisible();
                expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
            }
        });
    }

    test('keyboard navigation moves focus to the selected workspace heading', async ({ page }) => {
        await page.goto('/');
        await page.locator('[data-section="dataset-section"]').focus();
        await page.keyboard.press('Enter');
        await expect(page.locator('#dataset-section h2')).toBeFocused();
        await expect(page.locator('#model-section')).toBeHidden();
    });

    test('reduced motion disables decorative animation', async ({ page }) => {
        await page.emulateMedia({ reducedMotion: 'reduce' });
        await page.goto('/');
        await page.locator('.wizard-hat').hover();
        expect(await page.locator('.wizard-hat').evaluate(el => getComputedStyle(el).animationName)).toBe('none');
    });
});
