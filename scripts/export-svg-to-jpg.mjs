import { dirname, resolve } from 'path'
import sharp from 'sharp'
import { fileURLToPath } from 'url'

const __filename = fileURLToPath(import.meta.url)
const __dirname = dirname(__filename)

async function exportSvgToJpg() {
	const projectRoot = resolve(__dirname, '..')
	const inputPath = resolve(projectRoot, 'public', 'frogs-crystal-ball.svg')
	const outputPath = resolve(projectRoot, 'public', 'frogs-crystal-ball.jpg')

	const width = 1600
	const height = 1200

	await sharp(inputPath, { density: 300 })
		.resize({ width, height, fit: 'cover' })
		.flatten({ background: '#0c0e24' })
		.jpeg({ quality: 92, progressive: true, chromaSubsampling: '4:4:4' })
		.toFile(outputPath)

	// eslint-disable-next-line no-console
	console.log(`Exported JPG: ${outputPath}`)
}

exportSvgToJpg().catch(error => {
	// eslint-disable-next-line no-console
	console.error('Failed to export SVG to JPG:', error)
	process.exit(1)
})









