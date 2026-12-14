import { Header } from './components/Header';
import { Hero } from './components/Hero';
import { Presentation } from './components/Presentation';
import { Abstract } from './components/Abstract';
import { Methodology } from './components/Methodology';
import { Results } from './components/Results';
import { Ablations } from './components/Ablations';
import { Citation } from './components/Citation';
import { Footer } from './components/Footer';

export default function App() {
  return (
    <div className="min-h-screen flex flex-col">
      <Header />
      <main className="flex-grow">
        <Hero />
        <Presentation />
        <Abstract />
        <Methodology />
        <Results />
        <Ablations />
        <Citation />
      </main>
      <Footer />
    </div>
  );
}
